import { forecastEvidence } from './scenes';

export interface LessonCell {
  title: string;
  note: string;
  code: string;
}

export interface ReplayLesson {
  id: string;
  title: string;
  question: string;
  context: string;
  interpretation: string;
  challenge: string;
  original: string;
  source?: string;
  preset?: { label: string; before: string; after: string; interpretation: string };
  cells: LessonCell[];
}

export const replayGroups: { title: string; lessons: ReplayLesson[] }[] = [
  { title: 'Start here', lessons: [
    {
      id: '', title: 'Change what a program is told', original: 'Pocket forecast handoff',
      question: 'Why did the program open the gate in one run and stop in the other?',
      context: 'A program is trying to get a signal to its destination. It asks how long the signal will take if it leaves the gate alone. Both runs start in the same place. In one run, we tell the program the real arrival time. In the other, we give it a different time and see what it does.',
      interpretation: 'Compare what the program heard with the deadline printed above. In the default example, step 6 is too late, so the program tries opening the gate. Step 4 sounds early enough, so it stops. The real arrival did not change.',
      challenge: 'What if the gate starts open? Predict what the program will do after hearing the real arrival time, then try it.',
      preset: {
        label: 'Start with the gate open',
        before: 'starting_gate = "closed"',
        after: 'starting_gate = "open"',
        interpretation: 'With the gate already open, the real arrival is step 4, before the deadline. The program stops when it hears that answer. When it hears step 6 instead, it asks to open the gate even though the signal was already on time.',
      },
      source: forecastEvidence.record,
      cells: [
        { title: 'Check that only the answer changed', note: 'Both runs start in the same world, so the actual arrival should match.', code: `starting_gate = "closed"
world = f"shortcut-00-{starting_gate}"
deadline = next(item["deadline"] for item in record["fixtures"] if item["id"] == world)
rows = {row["mode"]: row for row in record["rows"] if row["fixture"] == world}
trials = [("Real answer", rows["natural"]), ("Changed answer", rows["swap"])]
arrivals = []
for name, row in trials:
    actual, shown = row["events"][1:3]  # The two arrival times in the saved data
    arrivals.append([name, f"Step {actual}", f"Step {shown}"])

print(f"The signal needs to arrive by step {deadline}.")
compare(["Run", "Actual arrival", "What the program heard"], arrivals)` },
        { title: 'See what the program did next', note: 'Reached means the signal arrived at its destination. A blank row means the program made no request to open the gate.', code: `def decision(row):
    result = row["events"][0]
    horizon = row["events"][7]  # How long the program asks to open the gate
    if result:
        return "Rejected"
    return f"Open for {horizon} steps" if horizon >= 0 else "Stop"

compare(["Run", "Next action"], [[name, decision(row)] for name, row in trials])

def reached(bits):
    return ["Reached" if bit else "Pending" for bit in bits]

timeline(leave_gate_alone=reached(trials[0][1]["target_timeline"]),
         after_real_answer=reached(trials[0][1]["followup_timeline"]),
         after_changed_answer=reached(trials[1][1]["followup_timeline"]))` },
      ],
    },
    {
      id: 'replay-viewer.html', title: 'Follow a program step by step', original: 'WASM replay viewer',
      question: 'What can a replay tell us about a program?',
      context: 'A trace is a sequence of observations of a run. This archive contains a recorded program, its initial memory, and the instructions and values observed during execution.',
      interpretation: 'Each column is one moment in the run. If the same instruction numbers keep appearing in the same order, the program is looping through those instructions.',
      challenge: 'In cell 2, set start to 8 and count to 12. Which instruction positions repeat?',
      source: new URL('../../voxel-replay/evidence/checkpoint-prefix-reuse/replay.json', import.meta.url).href,
      cells: [
        { title: 'Identify the recorded run', note: 'The initial memory values are inputs to the run. The number of observations can be much larger than the number of instructions.', code: `run = record["runs"]["rolling-519"]
print("Initial memory:", run["initial"])
print("Program length:", len(run["program"]))
print("Recorded observations:", len(run["trace"]))` },
        { title: 'Inspect an execution window', note: 'Each trace row starts with the recorded instruction position. Repeated positions help you spot a loop.', code: `start, count = 0, 12
positions = [step[0] for step in run["trace"][start:start + count]]
timeline(instruction_position=positions)
print("Unique positions:", sorted(set(positions)))` },
      ],
    },
  ] },
  { title: 'Pause, change, and resume', lessons: [
    {
      id: 'pocket-tape.html', title: 'Step a tape machine', original: 'Pocket tape machine',
      question: 'How does a small rule change the next state?',
      context: 'Picture a strip of numbered boxes and a pointer called the head. A rule tells the machine what to write in the selected box and where to move next. The saved run shows each move.',
      interpretation: 'The head row shows where the machine is. The cell value row shows what it left behind at the one address you selected.',
      challenge: 'Set example to "Grow unary" in cell 1 and Run all. Compare the head positions and the first cell that changes.',
      source: new URL('../../voxel-replay/evidence/pocket-tape/replay.json', import.meta.url).href,
      cells: [
        { title: 'Read the first transition', note: 'The before tuple holds the old state, head position, and symbol. The tape row is recorded after the transition.', code: `example = "Flip bits"
steps = record["runs"][example]
print("Before:", steps[0]["before"])
print("After: head", steps[0]["head"], "tape", steps[0]["tape"])` },
        { title: 'Follow the head and a cell', note: 'Position and value are different quantities. Comparing the aligned rows shows when the head leaves a changed cell behind.', code: `cell = 1
timeline(head=[step["head"] for step in steps],
         cell_value=[step["tape"][cell] for step in steps])
print(f"Showing tape cell {cell}.")` },
      ],
    },
    {
      id: 'pocket-universal.html', title: 'Extend a finite tape', original: 'Universal tape',
      question: 'Can a paused program continue with more space?',
      context: 'A program runs out of boxes on the right side of its tape. We save its place, give it more room, and see whether it can continue like a program that had enough room from the beginning.',
      interpretation: 'Think of each page hash as a fingerprint of the stored bytes. Different fingerprints tell you the bytes differ. The saved head position tells you where the program was working.',
      challenge: 'Increase the count in cell 2. Check whether page hashes can differ even when the recorded logical head follows the same continuation.',
      source: new URL('../../voxel-replay/evidence/pocket-tape-resume/replay.json', import.meta.url).href,
      cells: [
        { title: 'Inspect the saved boundary facts', note: 'These entries report the conditions at the edge. The transition list then records the continuation comparison.', code: `print("Boundary records:", len(record["boundaries"]))
print(record["boundaries"][0])
steps = record["transitions"]
print("Compared transitions:", len(steps))` },
        { title: 'Compare logical head and physical hashes', note: 'The saved head identifies the logical position. Page hashes cover the physical state of each run, including its tape allocation.', code: `count = 8
window = steps[:count]
timeline(head=[step["head"] for step in window],
         page_hashes=["Same" if s["short_sha256"] == s["wide_sha256"]
                      else "Different" for s in window])
print("First head position:", window[0]["head"])` },
      ],
    },
    {
      id: 'pocket-tape-fork.html', title: 'Change one byte in a saved run', original: 'Checkpoint fork',
      question: 'How soon does a one-byte edit become visible?',
      context: 'A checkpoint saves everything the program needs to continue. We make two copies of that saved state, change one byte in one copy, then see where the two runs begin to differ.',
      interpretation: 'Compare the rows from left to right. The first difference for this cell is when the edit becomes visible at that location.',
      challenge: 'Change cell to 1 in cell 2. A changed internal state may be visible before a particular tape cell differs.',
      source: new URL('../../voxel-replay/evidence/pocket-tape-fork/replay.json', import.meta.url).href,
      cells: [
        { title: 'Read the fork metadata', note: 'Both copies start from the same checkpoint. The archive gives the edited address and the first observed difference after resume.', code: `clean, fork = (record["runs"][key] for key in ("clean", "fork"))
print("Edited byte address:", record["fork_byte"])
print("First differing step after resume:", record["first_fork_step_after_resume"])` },
        { title: 'Compare a logical tape cell', note: 'A missing cell is treated as blank. Move the trace cursor to compare the two saved versions step by step.', code: `cell = 0
def values(run):
    return [s["logical"]["cells"].get(str(cell), 0) for s in run]

timeline(clean=values(clean), edited=values(fork))
print(f"Showing logical tape cell {cell}.")` },
      ],
    },
    {
      id: 'voxel-call-checkpoint.html', title: 'Pause in the middle of a function', original: 'Suspended passage',
      question: 'What must survive a pause inside a WASM function?',
      context: 'A function is a reusable group of instructions. This run was paused while a helper function was still working. The saved information shows where the helper was, what it was working with, and the instructions executed after it resumed.',
      interpretation: 'Call depth counts how many helper calls are still active. When it drops to zero, execution has returned from the helper to the main function.',
      challenge: 'In cell 2, extend the window to 16 instructions. Look for the first step where call depth returns to zero.',
      source: new URL('../../voxel-replay/evidence/voxel-call-checkpoint/replay.json', import.meta.url).href,
      cells: [
        { title: 'Read the instruction at the boundary', note: 'Call depth tells you whether the helper is still active. An instruction position alone gives only part of the picture.', code: `boundary = record["prefix"][-1]
print("Paused after step:", record["checkpoint_after"])
for field in ["pc", "depth", "stack", "locals"]:
    print(f"{field:8} {boundary[field]}")` },
        { title: 'Follow the helper as it returns', note: 'Scrub the original resumed instructions alongside their call depths.', code: `count = 12
suffix = record["suffix"][:count]
timeline(instruction=[s["opcode"] for s in suffix],
         call_depth=[s["depth"] for s in suffix])
print("Recorded observer return:", record["observer_return"])` },
      ],
    },
  ] },
  { title: 'Worlds and decisions', lessons: [
    {
      id: 'index.html', title: 'Change a voxel world', original: 'Voxel terrain',
      question: 'How can one terrain change affect later steps?',
      context: 'The 3D lab lets you change blocks in a world and see what that makes possible. This smaller Python example uses one row of tiles. When the gate is closed, the walker has to stay put.',
      interpretation: 'A repeated number means the agent stayed on the same tile for another step. The final number tells you how far it got.',
      challenge: 'Set dig_at to 3 or None. Predict the final position before you run both cells again.',
      cells: [
        { title: 'Define a one-dimensional world', note: 'A tile is a position in the world. The gate starts closed and can open once, on a tick you choose.', code: `gate_tile = 2
target_tile = 4
dig_at = 2
ticks = 6
print(f"Start 0 → gate {gate_tile} → target {target_tile}")` },
        { title: 'Run the same moves in two worlds', note: 'This teaching model holds the sequence of moves fixed so that opening the gate is the only change.', code: `def walk(open_tick):
    position, history = 0, []
    for tick in range(1, ticks + 1):
        next_tile = min(position + 1, target_tile)
        gate_open = open_tick is not None and tick >= open_tick
        if next_tile != gate_tile or gate_open:
            position = next_tile
        history.append(position)
    return history

timeline(gate_closed=walk(None), gate_opened=walk(dig_at))
print("Final position with the edit:", walk(dig_at)[-1])` },
      ],
    },
    {
      id: 'pocket.html', title: 'Open a passage', original: 'Pocket cartridge',
      question: 'Why does the second agent need to wait a tick?',
      context: 'One character digs to open a passage. Another tries to cross. This small Python example lets you change when the first character digs and see when the second can get through.',
      interpretation: 'Look for the first Cross. The agent can use the opening one step after Dig because the terrain changes at the end of the step.',
      challenge: 'Set dig_tick to 3. Which earlier crossing attempt is blocked in the new timeline?',
      cells: [
        { title: 'Choose when to dig', note: 'An edit scheduled on tick 2 is committed at the end of tick 2. The agent reads the state at the start of each tick.', code: `dig_tick = 2
attempts = [1, 2, 3, 4]
print("Dig on tick", dig_tick)
print("Attempt to cross on:", attempts)` },
        { title: 'Compare before and after the edit', note: 'The unchanged run stays blocked. The second row opens only after the edit has committed.', code: `def passage(dig):
    return ["Cross" if dig is not None and tick > dig else "Blocked"
            for tick in attempts]

edited = passage(dig_tick)
timeline(no_edit=passage(None), with_dig=edited)
print(list(zip(attempts, edited)))` },
      ],
    },
    {
      id: 'pocket-cellular.html', title: 'Follow a signal through a gate', original: 'Signal Relay',
      question: 'Where does a single gate change first affect a signal?',
      context: 'A signal spreads from one square to its neighbors at each step. Walls stop it. The saved runs show how far it spreads with the gate open and with the gate closed.',
      interpretation: 'The first column where the rows differ marks the first moment the gate matters for the cell you picked.',
      challenge: 'In the second Python cell, change cell = first_cell to cell = first_cell + 1. Rerun it to see when the square immediately to the right lights up.',
      source: new URL('../../voxel-replay/evidence/pocket-cellular-automata/replay.json', import.meta.url).href,
      cells: [
        { title: 'Find the first square that changes', note: 'The saved data numbers the squares left to right, row by row, starting at zero. The code turns that number into a column and row.', code: `tick, first_cell = record["first_signal_difference"]
width = record["scene"]["width"]
print("First difference:", tick, "at", (first_cell % width, first_cell // width))` },
        { title: 'Watch that cell over time', note: 'Each frame records which cells are active. Sequence step 1 corresponds to frame 0 here.', code: `cell = first_cell
frames = record["frames"]
def signal(branch):
    return ["Active" if frame[cell] else "Quiet" for frame in frames[branch]]

timeline(gate_open=signal("dig"), gate_closed=signal("omitted"))
print("Flat cell index:", cell)` },
      ],
    },
    {
      id: 'pocket-coupled.html', title: 'How much of a world do we need?', original: 'Rust → Signal → Rust',
      question: 'How far does a simulator need to look?',
      context: 'Imagine saving only the part of a world near the signal you care about. It takes less space, but a signal that travels beyond that region can bring back information you miss. The saved comparison shows exactly where the smaller view lost track.',
      interpretation: 'A small region can be enough for the first few steps. If it cuts off a path the signal will later use, the short calculation can miss the effect.',
      challenge: 'Set horizon to 4 in cell 2. The displayed path stops before the recorded disagreement. Explain why the shorter preview cannot establish agreement at tick 6.',
      source: new URL('../../voxel-replay/evidence/pocket-coupled-checkpoint/replay.json', import.meta.url).href,
      cells: [
        { title: 'Find the missed observation', note: 'The saved disagreement identifies the tick, coordinate, and the observed bit in each simulation.', code: `difference = record["first_short_observation_difference"]
print(difference)
print("Declared local horizon:", record["cases"]["dig"]["region"]["horizon"])` },
        { title: 'Follow the affected cells', note: 'The path shows the consecutive cells through which the effect propagates. It comes from the archived dig case.', code: `horizon = 6
path = [step for step in record["signal_path"] if step["tick"] <= horizon]
timeline(tick=[step["tick"] for step in path],
         affected_cell=[tuple(step["cell"]) for step in path])
print(f"Showing ticks up to {horizon}.")` },
      ],
    },
    {
      id: 'pocket-world-inference.html', title: 'Use a simulator’s answer', original: 'World inference',
      question: 'Does a changed simulator answer select a different tool?',
      context: 'A program asks a simulator a question, reads the answer, and decides what to ask next. The saved runs let you see what changes when it receives a different answer.',
      interpretation: 'The request row is the order of actions the program took. The reported result is what the program said. The computed result comes from the saved simulation.',
      challenge: 'Change the case name in cell 1 using the printed list, then compare the reported and computed results.',
      source: new URL('../../voxel-replay/evidence/pocket-world-inference/replay.json', import.meta.url).href,
      cells: [
        { title: 'Choose a recorded condition', note: 'List the available keys first, then select a saved run. The feedback tuples are the values returned to the controller.', code: `case = "delayed"
print("Cases:", list(record["cases"]))
run = record["cases"][case]
print("Recorded feedback:", run["feedback"])` },
        { title: 'Read the requests in sequence', note: 'Each request is made after the preceding feedback was available. The final line reports the answer.', code: `timeline(request=[" ".join(request) for request in run["requests"]])
print("Controller reported:", run["reported"])
print("Computed result:", run["computed"])` },
      ],
    },
    {
      id: 'pocket-world-statistics.html', title: 'Ask the same question in two worlds', original: 'Paired world statistics',
      question: 'Which changed fact switches the next tool call?',
      context: 'We ask the program the exact same question in two worlds that start differently. It checks how the signal will spread, then uses that answer to choose its next tool.',
      interpretation: 'A 1 in a forecast means the signal has arrived by that step. In this pair, the world with an arrival leads the program to select a different tool.',
      challenge: 'Print both runs’ feedback next to their tool choices. Compare the values that differ, then open the original lab for the irrelevant-edit control.',
      source: new URL('../../voxel-replay/evidence/pocket-world-statistics/switch.json', import.meta.url).href,
      cells: [
        { title: 'Make the comparison fair', note: 'Here the prompt and forecast horizon stay the same. The starting world is the difference between the two natural runs.', code: `worlds = record["record"]["runs"]["actual"]
low, high = worlds["0"], worlds["1"]
print("Same prompt:", low["prompt"] == high["prompt"])
print("Forecast horizon:", record["record"]["horizon"])` },
        { title: 'Compare forecasts and actions', note: 'Read the two saved forecasts side by side. Then look at the selected tool under each one.', code: `timeline(world_0=low["forecast"], world_1=high["forecast"])
print("World 0 tool:", low["prediction"]["tool"])
print("World 1 tool:", high["prediction"]["tool"])` },
      ],
    },
    {
      id: 'pocket-goal-planning.html', title: 'Choose an action before a deadline', original: 'Goal planning',
      question: 'When does opening a gate help reach a target?',
      context: 'A program has to get a signal to its destination by a deadline. The simulator lets it look ahead to see what happens if it waits or opens a gate.',
      interpretation: 'For each call, find the first 1 before the deadline. That tells you whether waiting or opening could meet the goal in the recorded world.',
      challenge: 'Choose a different saved example from cell 1’s printed keys. Check whether forecast feedback and the actual target histories still agree.',
      source: new URL('../../voxel-replay/evidence/pocket-goal-planning/replays.json', import.meta.url).href,
      cells: [
        { title: 'Inspect the calls', note: 'Action 0 waits, and action 1 opens the gate. The shown result is the feedback given to the controller.', code: `example = "actual"
print("Saved examples:", list(record["examples"]))
saved = record["examples"][example]
world = saved["record"]
run = world["runs"][example]
print("Deadline:", world["horizon"])
for call in run["calls"]:
    print("Action", call["action"], "→ shown", call["shown"])` },
        { title: 'Look for a target arrival', note: 'A 1 means the target has been reached. Compare the histories with the recorded action; some conditions end without a selection.', code: `tracks = {f"call_{i + 1}": call["target_history"]
          for i, call in enumerate(run["calls"])}
timeline(**tracks)
print("Selected action:", run["action"])` },
      ],
    },
    {
      id: 'pocket-paired-goals.html', title: 'Keep the world, change the goal', original: 'Paired goals',
      question: 'Can a different goal justify a different action?',
      context: 'One request says to avoid changing the world if possible. Another says to arrive as soon as possible. The program starts in the same world and gets the same number of simulator questions in both runs.',
      interpretation: 'Compare what the program recommends for each goal. Opening the gate can make sense when speed matters, while waiting can make sense when avoiding changes matters.',
      challenge: 'Switch budget to 1 in cell 1 and rerun. Find a goal where the lower budget changed the outcome.',
      source: new URL('../../voxel-replay/evidence/pocket-paired-goals/replays.json', import.meta.url).href,
      cells: [
        { title: 'Hold the start and budget fixed', note: 'Select only actual-feedback rows for this checkpoint and budget so the goal is the main change being compared.', code: `world_id, budget = "shortcut-00", 2
pair = {row["objective"]: row["run"] for row in record["examples"]
        if row["id"] == world_id and row["budget"] == budget and row["mode"] == "actual"}
print("Same checkpoint:", len({run["checkpoint_sha256"] for run in pair.values()}) == 1)
print("Goals:", list(pair))` },
        { title: 'Compare what each goal chooses', note: 'Each trace column represents one simulator call. The action selected at the end can be missing when the budget was insufficient.', code: `names = {0: "Wait", 1: "Open", 2: "Neither action", None: "No selection"}
for goal, run in pair.items():
    print(goal, "→", names.get(run["action"], run["action"]))
timeline(**{goal: [names.get(call["action"], call["action"])
                   for call in run["calls"]] for goal, run in pair.items()})` },
      ],
    },
  ] },
  { title: 'Compare implementations', lessons: [
    {
      id: 'dependency-fusion.html', title: 'Compare compiler implementations', original: 'Dependency fusion',
      question: 'Can fewer instructions preserve the same output?',
      context: 'One program calculates two parts separately. Another combines them into a single pass, a change called fusion. The saved runs let you count the instructions each one needed and inspect the fingerprint of the expected output bytes.',
      interpretation: 'Compare the two numbers in each column. The difference is the number of instructions saved for that input. The recorded fingerprint identifies the expected output bytes.',
      challenge: 'Set case to 1 in cell 1 and rerun. Look for inputs where fusion saved zero steps and inputs where it saved many.',
      source: new URL('../../voxel-replay/evidence/dependent-synthesis-v65/outcomes.json', import.meta.url).href,
      cells: [
        { title: 'Read one paired example', note: 'Each row gives both recorded step counts for the same input and its expected output-page digest.', code: `case = 0
sample = record["examples"][case]
checks = sample["checks"]
for row in checks:
    print("Input", row["n"], "| steps", row["steps"], "| page", row["page"][:12])` },
        { title: 'Compare the measured step counts', note: 'Choose a column to compare the two implementations for one input.', code: `timeline(input_value=[r["n"] for r in checks],
         staged=[r["steps"][0] for r in checks],
         fused=[r["steps"][1] for r in checks])
print("Steps saved:", [r["steps"][0] - r["steps"][1] for r in checks])` },
      ],
    },
  ] },
];

export const replayLessons = replayGroups.flatMap((group) => group.lessons);
