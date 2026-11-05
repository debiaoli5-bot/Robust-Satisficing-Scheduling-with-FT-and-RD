"""Branch-and-bound algorithm for single-machine scheduling."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from time import perf_counter
from typing import Deque, Mapping, Optional, Tuple

from scipy.optimize import linprog

JobId = int  # Integer identifier for a job.
SetupMatrix = Mapping[Tuple[JobId, JobId], float]  # Setup time keyed by (previous, next) job.

@dataclass(frozen=True)
class SchedulingInstance:
    """Scheduling instance input data."""

    jobs: Tuple[JobId, ...]  # Real jobs, excluding the dummy job.
    processing_time: Mapping[JobId, float]  # Processing-time input for each job.
    release_date: Mapping[JobId, float]  # Release-date input for each job.
    setup_times: SetupMatrix  # Setup times for job transitions.
    initial_job: JobId = 0  # Dummy job preceding the first scheduled job.

    def __post_init__(self) -> None:
        if len(set(self.jobs)) != len(self.jobs):
            raise ValueError("Job IDs must be unique.")
        if self.initial_job in self.jobs:
            raise ValueError("The dummy initial job must not be in jobs.")
        for job in self.jobs:
            if job not in self.processing_time or job not in self.release_date:
                raise ValueError(f"Missing processing time or release date for job {job}.")
            if self.processing_time[job] < 0:
                raise ValueError(f"Processing time for job {job} must be nonnegative.")
        for previous in (self.initial_job, *self.jobs):
            for following in self.jobs:
                if (previous, following) not in self.setup_times:
                    raise ValueError(f"Missing setup time for transition {(previous, following)}.")
                if self.setup_times[(previous, following)] < 0:
                    raise ValueError(f"Setup time for transition {(previous, following)} must be nonnegative.")

    def setup(self, previous: JobId, following: JobId) -> float:
        """Return the setup time for an ordered transition."""
        return float(self.setup_times[(previous, following)])

@dataclass(frozen=True)
class _Node:
    """Search state defined by a fixed sequence prefix."""

    sequence: Tuple[JobId, ...]
    remaining: Tuple[JobId, ...]  # Unscheduled jobs.
    last_job: JobId  # Last job in the prefix, or the dummy job.
    completion_time: float
    partial_tft: float  # TFT accumulated over the fixed prefix.
    lower_bound: float

@dataclass(frozen=True)
class BBResult:
    status: str
    objective: float  # TFT of the best complete sequence found.
    lower_bound: float
    gap: float  # Relative difference between the reported bounds.
    sequence: Tuple[JobId, ...]
    runtime: float
    nodes_generated: int
    nodes_explored: int
    nodes_pruned: int

def _advance(
    instance: SchedulingInstance,
    previous: JobId,
    job: JobId,
    completion_time: float,
) -> Tuple[float, float]:
    """Return the new completion time and this job's flow time."""
    # Wait until both the machine and the job are available.
    start = max(completion_time, float(instance.release_date[job]))
    completion = start + instance.setup(previous, job) + float(instance.processing_time[job])
    return completion, completion - float(instance.release_date[job])  # Flow time C_j - r_j.

def evaluate_sequence(instance: SchedulingInstance, sequence: Tuple[JobId, ...]) -> float:
    """Evaluate total flow time for a complete sequence."""
    if len(sequence) != len(instance.jobs) or set(sequence) != set(instance.jobs):
        raise ValueError("sequence must contain every job exactly once.")

    completion_time = 0.0
    total_flow_time = 0.0
    previous = instance.initial_job
    for job in sequence:
        completion_time, flow_time = _advance(instance, previous, job, completion_time)
        total_flow_time += flow_time
        previous = job
    return total_flow_time

def _lower_bound(
    instance: SchedulingInstance,
    remaining: Tuple[JobId, ...],
    completion_time: float,
    partial_tft: float,
) -> float:
    """Solve an LP relaxation of the scheduling subproblem at this node."""
    count = len(remaining)  # Number of jobs in the remaining subproblem.
    if count == 0:
        return partial_tft

    # Index the relaxed assignment variables followed by completion times.
    assignment_count = count * count  # One variable per position-job pair.
    variable_count = assignment_count + count

    def x_index(position: int, job_index: int) -> int:
        return position * count + job_index

    def c_index(position: int) -> int:
        return assignment_count + position

    # Minimize the remaining completion times minus release dates.
    objective = [0.0] * variable_count
    for position in range(count):
        objective[c_index(position)] = 1.0
        for job_index, job in enumerate(remaining):
            objective[x_index(position, job_index)] = -float(instance.release_date[job])

    # Enforce one job per position and one position per job.
    equality_rows = []
    equality_rhs = []  # Right-hand sides of assignment equalities.

    for job_index in range(count):
        row = [0.0] * variable_count
        for position in range(count):
            row[x_index(position, job_index)] = 1.0
        equality_rows.append(row)
        equality_rhs.append(1.0)

    for position in range(count):
        row = [0.0] * variable_count
        for job_index in range(count):
            row[x_index(position, job_index)] = 1.0
        equality_rows.append(row)
        equality_rhs.append(1.0)

    # Enforce relaxed completion-time and release-date constraints.
    inequality_rows = []
    inequality_rhs = []  # Right-hand sides of completion-time inequalities.
    for position in range(count):

        row = [0.0] * variable_count
        row[c_index(position)] = -1.0
        for job_index, job in enumerate(remaining):
            row[x_index(position, job_index)] = float(instance.processing_time[job])
        if position == 0:
            inequality_rhs.append(-completion_time)
        else:
            row[c_index(position - 1)] = 1.0
            inequality_rhs.append(0.0)
        inequality_rows.append(row)

        for job_index, job in enumerate(remaining):
            row = [0.0] * variable_count
            row[x_index(position, job_index)] = (
                float(instance.release_date[job])
                + float(instance.processing_time[job])
            )
            row[c_index(position)] = -1.0
            inequality_rows.append(row)
            inequality_rhs.append(0.0)

    # Relax assignments to continuous variables.
    bounds = [(0.0, None)] * assignment_count + [
        (completion_time, None)
    ] * count
    result = linprog(
        c=objective,
        A_ub=inequality_rows,
        b_ub=inequality_rhs,
        A_eq=equality_rows,
        b_eq=equality_rhs,
        bounds=bounds,
        method="highs",
    )

    if not result.success:
        # Use an independent-job lower bound if the LP does not solve.

        independent_lb = sum(
            max(completion_time, float(instance.release_date[job]))
            + float(instance.processing_time[job])
            - float(instance.release_date[job])
            for job in remaining
        )
        return partial_tft + independent_lb

    lp_value = float(result.fun)
    tolerance = 1e-8 * max(1.0, abs(lp_value))  # Allow for numerical rounding.
    return partial_tft + max(0.0, lp_value - tolerance)

def _greedy_completion(instance: SchedulingInstance, node: _Node) -> Tuple[Tuple[JobId, ...], float]:
    """Complete a prefix by repeatedly selecting the smallest candidate flow time."""
    sequence = list(node.sequence)
    remaining = list(node.remaining)
    last_job = node.last_job
    completion_time = node.completion_time
    total_flow_time = node.partial_tft  # Initialize TFT from the fixed prefix.

    while remaining:

        def candidate(job: JobId) -> Tuple[float, float, JobId]:
            next_completion, flow_time = _advance(instance, last_job, job, completion_time)
            return flow_time, next_completion, job

        # Select the smallest candidate flow time G_j.
        flow_time, next_completion, selected = min(candidate(job) for job in remaining)
        sequence.append(selected)
        remaining.remove(selected)
        total_flow_time += flow_time
        completion_time = next_completion
        last_job = selected

    return tuple(sequence), total_flow_time

def solve_branch_and_bound(
    instance: SchedulingInstance,
    strategy: str = "bfs",
    time_limit: Optional[float] = None,  # Optional runtime limit in seconds.
    tau: Optional[float] = None,  # Optional TFT target for early termination.
) -> BBResult:
    """Search until the queue is empty, the time limit expires, or TFT <= tau."""
    if strategy not in {"bfs", "dfs"}:
        raise ValueError("strategy must be 'bfs' or 'dfs'.")
    if time_limit is not None and time_limit <= 0:
        raise ValueError("time_limit must be positive or None.")

    start = perf_counter()
    jobs = tuple(instance.jobs)
    root = _Node(
        sequence=(),
        remaining=jobs,
        last_job=instance.initial_job,
        completion_time=0.0,
        partial_tft=0.0,
        lower_bound=_lower_bound(instance, jobs, 0.0, 0.0),
    )

    # Generate the initial sequence and upper bound.
    incumbent_sequence, incumbent_value = _greedy_completion(instance, root)
    nodes_generated = 1
    nodes_explored = 0
    nodes_pruned = 0

    if strategy == "bfs":
        queue: Deque[_Node] = deque([root])
        pop_node = queue.popleft  # BFS selects the oldest open node.
    else:
        queue = deque([root])
        pop_node = queue.pop  # DFS selects the newest open node.

    status = "optimal"
    while queue:
        # Stop when a complete feasible sequence meets the target.
        if tau is not None and incumbent_value <= tau:
            status = "target_reached"
            break
        if time_limit is not None and perf_counter() - start >= time_limit:
            status = "time_limit"
            break

        # Select a node and apply bound pruning.
        node = pop_node()
        nodes_explored += 1

        if node.lower_bound >= incumbent_value:
            nodes_pruned += 1
            continue

        # Complete the prefix and update the upper bound.
        candidate_sequence, candidate_value = _greedy_completion(instance, node)
        if candidate_value < incumbent_value:
            incumbent_sequence, incumbent_value = candidate_sequence, candidate_value

        if tau is not None and incumbent_value <= tau:
            queue.append(node)  # Retain this subproblem when reporting the final LB.
            status = "target_reached"
            break

        if not node.remaining:
            if node.partial_tft < incumbent_value:
                incumbent_sequence, incumbent_value = node.sequence, node.partial_tft
            continue

        # Branch on the next unscheduled job.
        children = []
        for job in node.remaining:
            completion, flow_time = _advance(
                instance, node.last_job, job, node.completion_time
            )
            child_sequence = node.sequence + (job,)
            child_remaining = tuple(j for j in node.remaining if j != job)
            child_tft = node.partial_tft + flow_time
            child = _Node(
                sequence=child_sequence,
                remaining=child_remaining,
                last_job=job,
                completion_time=completion,
                partial_tft=child_tft,
                lower_bound=_lower_bound(
                    instance, child_remaining, completion, child_tft
                ),
            )
            nodes_generated += 1

            # Obtain a feasible upper bound before testing the child.
            child_sequence_ub, child_ub = _greedy_completion(instance, child)
            if child_ub < incumbent_value:
                incumbent_sequence, incumbent_value = child_sequence_ub, child_ub

            if tau is not None and incumbent_value <= tau:
                queue.append(node)  # Retain this subproblem when reporting the final LB.
                status = "target_reached"
                break

            # Discard children that cannot improve the incumbent.
            if child.lower_bound >= incumbent_value:
                nodes_pruned += 1
            else:
                children.append(child)

        if status == "target_reached":
            break

        # Insert children in the order required by the search strategy.
        if strategy == "bfs":
            queue.extend(children)
        else:
            queue.extend(reversed(children))

    # Report the incumbent and the lower bound of the open search frontier.
    runtime = perf_counter() - start
    if queue:
        global_lower_bound = min(node.lower_bound for node in queue)

        global_lower_bound = min(global_lower_bound, incumbent_value)
    else:
        global_lower_bound = incumbent_value

    gap = max(0.0, (incumbent_value - global_lower_bound) / max(1.0, abs(incumbent_value)))
    return BBResult(
        status=status,
        objective=incumbent_value,
        lower_bound=global_lower_bound,
        gap=gap,
        sequence=incumbent_sequence,
        runtime=runtime,
        nodes_generated=nodes_generated,
        nodes_explored=nodes_explored,
        nodes_pruned=nodes_pruned,
    )
