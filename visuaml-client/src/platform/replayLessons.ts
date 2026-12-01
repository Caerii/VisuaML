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
  preset: { label: string; returnLabel: string; cell?: number; before: string; after: string; interpretation: string };
  figure: { kind: 'sequence' | 'line' | 'bars'; title: string; series?: string[]; xLabel?: string; ceiling?: number; startAt?: number };
  cells: LessonCell[];
}

export const replayGroups: { title: string; lessons: ReplayLesson[] }[] = [
  { title: 'Debug a decision', lessons: [
    {
      id: '', title: 'Change what a program is told', original: 'Pocket forecast handoff',
      question: 'The signal will miss its deadline. Why does the controller stop?',
      context: 'A controller can open a shortcut to get a signal to its destination. In one saved run it opens the gate. In another it stops, even though the signal is late. Replay the decisions to check whether the world changed or the controller was given a different forecast.',
      interpretation: 'Compare what the program heard with the deadline printed above. In the default example, step 6 is too late, so the program tries opening the gate. Step 4 sounds early enough, so it stops. The real arrival did not change.',
      challenge: 'What if the gate starts open? Predict what the program will do after hearing the real arrival time, then try it.',
      preset: {
        label: 'Start with the gate open', returnLabel: 'Start with the gate closed',
        before: 'starting_gate = "closed"',
        after: 'starting_gate = "open"',
        interpretation: 'With the gate already open, the real arrival is step 4, before the deadline. The program stops when it hears that answer. When it hears step 6 instead, it asks to open the gate even though the signal was already on time.',
      },
      figure: { kind: 'sequence', title: 'When the signal reaches its destination' },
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
      id: 'pocket-goal-planning.html', title: 'Choose an action before a deadline', original: 'Goal planning',
      question: 'When does opening a gate help reach a target?',
      context: 'A program has to get a signal to its destination by a deadline. The simulator lets it look ahead to see what happens if it waits or opens a gate.',
      interpretation: 'For each call, find the first 1 before the deadline. That tells you whether waiting or opening could meet the goal in the recorded world.',
      challenge: "Tell the program that waiting works. Does it still test opening the gate?",
      preset: { label: "Tell it waiting works", returnLabel: "Use the real forecast", before: "example = \"actual\"", after: "example = \"swap_wait\"", interpretation: "The changed answer makes the program choose Wait without testing Open. In the recorded Wait simulation, the signal never reaches the target." },
      figure: { kind: "sequence", title: "When each tested action reaches the target" },
      source: new URL('../../voxel-replay/evidence/pocket-goal-planning/replays.json', import.meta.url).href,
      cells: [
        { title: 'Inspect the calls', note: 'Action 0 waits, and action 1 opens the gate. The shown result is the feedback given to the controller.', code: `example = "actual"
saved = record["examples"][example]
world = saved["record"]
run = world["runs"][example]
print("Deadline:", world["horizon"])
actions = {0: "Wait", 1: "Open", 2: "Neither", -1: "No selection"}
compare(["Tried action", "Arrival reported"],
        [[actions[call["action"]], "Yes" if call["shown"] > 0 else "No" if call["shown"] == 0 else "No answer"]
         for call in run["calls"]])` },
        { title: 'Look for a target arrival', note: 'A 1 means the target has been reached. Compare the histories with the recorded action; some conditions end without a selection.', code: `tracks = {actions[call["action"]]: ["Reached" if bit else "Pending" for bit in call["target_history"]]
          for call in run["calls"]}
tracks.setdefault("Open", [])
timeline(**tracks)
print("Selected action:", actions[run["action"]])` },
      ],
    },
    {
      id: 'pocket-world-inference.html', title: 'Use a simulator’s answer', original: 'World inference',
      question: 'Does a changed simulator answer select a different tool?',
      context: 'A program asks a simulator a question, reads the answer, and decides what to ask next. The saved runs let you see what changes when it receives a different answer.',
      interpretation: 'The request row is the order of actions the program took. The reported result is what the program said. The computed result comes from the saved simulation.',
      challenge: "Give the program a different simulator answer. Which tool does it choose next?",
      preset: { label: "Use the substituted answer", returnLabel: "Use the real answer", before: "case = \"delayed\"", after: "case = \"delayed_substitute\"", interpretation: "The first tool stays Alpha. The substituted answer changes the next tool from Beta to Gamma and the reported result from 0 to 1. The saved simulator result stays 0." },
      figure: { kind: "sequence", title: "How an answer changes the next request", xLabel: "Program event" },
      source: new URL('../../voxel-replay/evidence/pocket-world-inference/replay.json', import.meta.url).href,
      cells: [
        { title: 'Choose a recorded condition', note: 'The two values are what the simulator measured and what the program received.', code: `case = "delayed"
run = record["cases"][case]
actual, shown = run["feedback"][0][1:3]
compare(["Measurement", "Result"], [["Simulator’s actual answer", actual], ["Answer given to the program", shown]])` },
        { title: 'Read the requests in sequence', note: 'Each request is made after the preceding feedback was available. The final line reports the answer.', code: `def label(event):
    if event and event[0] == "call":
        return f"Ask {event[1].capitalize()}"
    return f"Report {event[1]}" if event and event[0] == "answer" else "Stop"

timeline(program=[label(event) for event in run["requests"]])
compare(["Result", "Value"], [["Program reported", run["reported"]], ["Simulator computed", run["computed"]]])` },
      ],
    },
    {
      id: 'pocket-world-statistics.html', title: 'Ask the same question in two worlds', original: 'Paired world statistics',
      question: 'Which changed fact switches the next tool call?',
      context: 'We ask the program the exact same question in two worlds that start differently. It checks how the signal will spread, then uses that answer to choose its next tool.',
      interpretation: 'A 1 in a forecast means the signal has arrived by that step. In this pair, the world with an arrival leads the program to select a different tool.',
      challenge: "Swap the answers while keeping both worlds fixed. Do the tool choices switch worlds?",
      preset: { label: "Swap the answers", returnLabel: "Use the matching answers", before: "feedback = \"actual\"", after: "feedback = \"swapped\"", interpretation: "World 0 still has no arrival and world 1 still has an arrival. The selected tools switch when the answers switch." },
      figure: { kind: "sequence", title: "What actually arrives in each world" },
      source: new URL('../../voxel-replay/evidence/pocket-world-statistics/switch.json', import.meta.url).href,
      cells: [
        { title: 'Make the comparison fair', note: 'Here the prompt and forecast horizon stay the same. The starting world is the difference between the two natural runs.', code: `feedback = "actual"
worlds = record["record"]["runs"][feedback]
low, high = worlds["0"], worlds["1"]
print("Same prompt:", low["prompt"] == high["prompt"])
print("Forecast horizon:", record["record"]["horizon"])` },
        { title: 'Compare forecasts and actions', note: 'Read the two saved forecasts side by side. Then look at the selected tool under each one.', code: `def arrives(bits):
    return ["Reached" if bit else "Pending" for bit in bits]

timeline(world_0=arrives(low["forecast"]), world_1=arrives(high["forecast"]))
compare(["World", "Actual answer", "Answer heard", "Tool chosen"],
        [[f"World {i}", row["feedback"][0][1], row["feedback"][0][2], row["prediction"]["tool"].capitalize()]
         for i, row in enumerate((low, high))])` },
      ],
    },
    {
      id: 'pocket-paired-goals.html', title: 'Keep the world, change the goal', original: 'Paired goals',
      question: 'Can a different goal justify a different action?',
      context: 'One request says to avoid changing the world if possible. Another says to arrive as soon as possible. The program starts in the same world and gets the same number of simulator questions in both runs.',
      interpretation: 'Compare what the program recommends for each goal. Opening the gate can make sense when speed matters, while waiting can make sense when avoiding changes matters.',
      challenge: "Allow one simulator question instead of two. Which goal still gets a recommendation?",
      preset: { label: "Allow one question", returnLabel: "Allow two questions", before: "world_id, budget = \"shortcut-00\", 2", after: "world_id, budget = \"shortcut-00\", 1", interpretation: "One question is enough to recommend Wait when avoiding an edit is the priority. When earliest arrival is the goal, the recorded program makes no recommendation with that limit." },
      figure: { kind: "sequence", title: "Which actions get checked for each goal", xLabel: "Simulator question" },
      source: new URL('../../voxel-replay/evidence/pocket-paired-goals/replays.json', import.meta.url).href,
      cells: [
        { title: 'Hold the start and budget fixed', note: 'Select only actual-feedback rows for this checkpoint and budget so the goal is the main change being compared.', code: `world_id, budget = "shortcut-00", 2
pair = {row["objective"]: row["run"] for row in record["examples"]
        if row["id"] == world_id and row["budget"] == budget and row["mode"] == "actual"}
print("Same checkpoint:", len({run["checkpoint_sha256"] for run in pair.values()}) == 1)
print("Goals:", list(pair))` },
        { title: 'Compare what each goal chooses', note: 'Each trace column represents one simulator call. The action selected at the end can be missing when the budget was insufficient.', code: `names = {0: "Wait", 1: "Open", 2: "Neither action", None: "No selection"}
goals = {"edits": "Avoid edits", "speed": "Arrive earlier"}
compare(["Goal", "Recommendation"],
        [[goals[goal], names[run["action"]]] for goal, run in pair.items()])
timeline(avoid_edits=[names[call["action"]] for call in pair["edits"]["calls"]],
         arrive_earlier=[names[call["action"]] for call in pair["speed"]["calls"]])` },
      ],
    },
  ] },
  { title: 'Find where two runs diverge', lessons: [
    {
      id: 'pocket-coupled.html', title: 'How much of a world do we need?', original: 'Rust → Signal → Rust',
      question: 'How far does a simulator need to look?',
      context: 'Imagine saving only the part of a world near the signal you care about. It takes less space, but a signal that travels beyond that region can bring back information you miss. The saved comparison shows exactly where the smaller view lost track.',
      interpretation: 'A small region can be enough for the first few steps. If it cuts off a path the signal will later use, the short calculation can miss the effect.',
      challenge: "Try the smaller saved region. Does its forecast still agree with the whole world?",
      preset: { label: "Use the smaller region", returnLabel: "Use the original region", before: "case = \"dig\"", after: "case = \"short_halo\"", interpretation: "The whole world sees the signal arrive at step 6. The smaller region still reads Quiet. The earlier agreement hid this missed arrival." },
      figure: { kind: "sequence", title: "What the whole world and the selected region see" },
      source: new URL('../../voxel-replay/evidence/pocket-coupled-checkpoint/replay.json', import.meta.url).href,
      cells: [
        { title: 'Find the missed observation', note: 'Both forecasts read the same square. Only the amount of the world retained for the smaller forecast changes.', code: `case = "dig"
run = record["cases"][case]
print("Both forecasts look six steps ahead at square (14, 8).")` },
        { title: 'Follow the affected cells', note: 'Compare what each forecast sees at that square. Quiet means the signal has not arrived.', code: `def reads(region):
    return ["Active" if step["value"] else "Quiet" for step in run[region]["observations"]]

full, cropped = reads("full"), reads("regional")
timeline(whole_world=full, selected_region=cropped)
first = next((i for i, pair in enumerate(zip(full, cropped), 1) if pair[0] != pair[1]), None)
print(f"First disagreement: step {first}" if first else "The two forecasts agree through step 6.")` },
      ],
    },
    {
      id: 'pocket-cellular.html', title: 'Follow a signal through a gate', original: 'Signal Relay',
      question: 'Where does a single gate change first affect a signal?',
      context: 'A signal spreads from one square to its neighbors at each step. Walls stop it. The saved runs show how far it spreads with the gate open and with the gate closed.',
      interpretation: 'The first column where the rows differ marks the first moment the gate matters for the cell you picked.',
      challenge: "Look one square farther from the gate. How much later does the signal reach it?",
      preset: { label: "Watch the next square to the right", returnLabel: "Watch the gate square", cell: 1, before: "cell = first_cell", after: "cell = first_cell + 1", interpretation: "With the gate open, the next square first lights up at world step 2, one step after the gate square. With the gate closed, it stays quiet throughout the recording." },
      figure: { kind: "sequence", title: "Arrival with the gate open and closed", xLabel: "World step", startAt: 0 },
      source: new URL('../../voxel-replay/evidence/pocket-cellular-automata/replay.json', import.meta.url).href,
      cells: [
        { title: 'Find the first square that changes', note: 'The saved data numbers the squares left to right, row by row, starting at zero. The code turns that number into a column and row.', code: `tick, first_cell = record["first_signal_difference"]
width = record["scene"]["width"]
print("First difference:", tick, "at", (first_cell % width, first_cell // width))` },
        { title: 'Watch that cell over time', note: 'Both maps show the same world step. Watch whether the signal reaches the outlined square.', code: `cell = first_cell
frames = record["frames"]
def signal(branch):
    return ["Active" if frame[cell] else "Quiet" for frame in frames[branch]]

timeline(gate_open=signal("dig"), gate_closed=signal("omitted"))
scene = record["scene"]
signal_map(width, scene["height"], scene["walls"], scene["gate"], cell, frames["dig"], frames["omitted"])
selected = signal("dig")
arrival = next((step for step, value in enumerate(selected) if value == "Active"), None)
print(f"Square ({cell % width}, {cell // width}) · first lights up at world step {arrival}")` },
      ],
    },
    {
      id: 'index.html', title: 'Change a voxel world', original: 'Voxel terrain',
      question: 'How can one terrain change affect later steps?',
      context: 'The 3D lab lets you change blocks in a world and see what that makes possible. This smaller Python example uses one row of tiles. When the gate is closed, the walker has to stay put.',
      interpretation: 'A repeated number means the agent stayed on the same tile for another step. The final number tells you how far it got.',
      challenge: "Delay opening the gate until step 5. How far can the walker get in six steps?",
      preset: { label: "Open the gate at step 5", returnLabel: "Open the gate at step 2", before: "dig_at = 2", after: "dig_at = 5", interpretation: "The walker waits on tile 1 through step 4. It can move at step 5, but only reaches tile 3 by the end." },
      figure: { kind: "line", title: "Walker position along the path", ceiling: 4 },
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
      challenge: "Dig one step later. What happens to the first successful crossing?",
      preset: { label: "Dig at step 3", returnLabel: "Dig at step 2", before: "dig_tick = 2", after: "dig_tick = 3", interpretation: "The attempt at step 3 is now blocked. The character first crosses at step 4 because it checks the passage before that step’s dig takes effect." },
      figure: { kind: "sequence", title: "When the second character gets through" },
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
print("First successful crossing: step", attempts[edited.index("Cross")] if "Cross" in edited else "none")` },
      ],
    },
    {
      id: 'pocket-tape-fork.html', title: 'Change one byte in a saved run', original: 'Checkpoint fork',
      question: 'How soon does a one-byte edit become visible?',
      context: 'A checkpoint saves everything the program needs to continue. We make two copies of that saved state, change one byte in one copy, then see where the two runs begin to differ.',
      interpretation: 'Compare the rows from left to right. The first difference for this cell is when the edit becomes visible at that location.',
      challenge: "Watch the next box. Does it reveal which copy you edited?",
      preset: { label: "Watch box 1", returnLabel: "Watch box 0", cell: 1, before: "cell = 0", after: "cell = 1", interpretation: "Both copies leave box 1 blank until they write the same value there. Watching only this box would miss the difference visible immediately in box 0." },
      figure: { kind: "line", title: "Value stored in the selected box", ceiling: 2 },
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
  ] },
  { title: 'Check a rewrite', lessons: [
    {
      id: 'dependency-fusion.html', title: 'Compare compiler implementations', original: 'Dependency fusion',
      question: 'Can fewer instructions preserve the same output?',
      context: 'One program calculates two parts separately. Another combines them into a single pass, a change called fusion. The saved runs let you count the instructions each one needed and inspect the fingerprint of the expected output bytes.',
      interpretation: 'Compare the two numbers in each column. The difference is the number of instructions saved for that input. The recorded fingerprint identifies the expected output bytes.',
      challenge: "Try input 2 instead of 1. How does the instruction saving change?",
      preset: { label: "Use input 2", returnLabel: "Use input 1", before: "input_value = 1", after: "input_value = 2", interpretation: "For input 2 the fused version uses 389 instructions instead of 572, saving 183. At input 1 it saved 96. Each pair has its own expected output fingerprint." },
      figure: { kind: "bars", title: "Instructions executed", ceiling: 600 },
      source: new URL('../../voxel-replay/evidence/dependent-synthesis-v65/outcomes.json', import.meta.url).href,
      cells: [
        { title: 'Read one paired example', note: 'Pick one input, then identify the fingerprint expected from that calculation.', code: `input_value = 1
checks = record["examples"][0]["checks"]
measurement = next(row for row in checks if row["n"] == input_value)
print(f"Input: {input_value}")
print("Expected output fingerprint:", measurement["page"][:12])` },
        { title: 'Compare the measured step counts', note: 'Both bars use the same scale. Compare the number of instructions executed for this input.', code: `staged, fused = measurement["steps"]
timeline(staged=[staged], fused=[fused])
print("Instructions saved:", staged - fused)` },
      ],
    },
  ] },
  { title: 'Inspect the saved program', lessons: [
    {
      id: 'replay-viewer.html', title: 'Follow a program step by step', original: 'WASM replay viewer',
      question: 'What can a replay tell us about a program?',
      context: 'A trace is a sequence of observations of a run. This archive contains a recorded program, its initial memory, and the instructions and values observed during execution.',
      interpretation: 'Each column is one moment in the run. If the same instruction numbers keep appearing in the same order, the program is looping through those instructions.',
      challenge: "Switch to another saved program. Can you still spot a loop?",
      preset: { label: "Inspect the second program", returnLabel: "Inspect the first program", before: "run = record[\"runs\"][\"rolling-519\"]", after: "run = record[\"runs\"][\"independent\"]", interpretation: "The second program repeatedly returns to instruction 3 and runs 3 → 4 → 5 → 6. Look for the repeating pattern even though these are two different programs." },
      figure: { kind: "line", title: "Instruction number", xLabel: "Recorded observation" },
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
    {
      id: 'voxel-call-checkpoint.html', title: 'Pause in the middle of a function', original: 'Suspended passage',
      question: 'What must survive a pause inside a WASM function?',
      context: 'A function is a reusable group of instructions. This run was paused while a helper function was still working. The saved information shows where the helper was, what it was working with, and the instructions executed after it resumed.',
      interpretation: 'Call depth counts how many helper calls are still active. When it drops to zero, execution has returned from the helper to the main function.',
      challenge: "Continue one instruction further. Is the helper still running when memory is written?",
      preset: { label: "Include the memory write", returnLabel: "Stop at the return", cell: 1, before: "count = 3", after: "count = 4", interpretation: "The helper returns at observation 3. The write that follows has no active helper. Execution was back in the calling function before memory changed." },
      figure: { kind: "sequence", title: "Where execution returns to the caller", xLabel: "Instruction after resume" },
      source: new URL('../../voxel-replay/evidence/voxel-call-checkpoint/replay.json', import.meta.url).href,
      cells: [
        { title: 'Read the instruction at the boundary', note: 'Call depth tells you whether the helper is still active. An instruction position alone gives only part of the picture.', code: `boundary = record["prefix"][-1]
print("Paused after step:", record["checkpoint_after"])
for field in ["pc", "depth", "stack", "locals"]:
    print(f"{field:8} {boundary[field]}")` },
        { title: 'Follow the helper as it returns', note: 'Scrub the original resumed instructions alongside their call depths.', code: `count = 3
suffix = record["suffix"][:count]
timeline(instruction=[s["opcode"] for s in suffix],
         active_function=["Helper" if s["depth"] else "Caller" for s in suffix])
print("Recorded observer return:", record["observer_return"])` },
      ],
    },
    {
      id: 'pocket-tape.html', title: 'Step a tape machine', original: 'Pocket tape machine',
      question: 'How does a small rule change the next state?',
      context: 'Picture a strip of numbered boxes and a pointer called the head. A rule tells the machine what to write in the selected box and where to move next. The saved run shows each move.',
      interpretation: 'The head row shows where the machine is. The cell value row shows what it left behind at the one address you selected.',
      challenge: "Switch to the rule that adds a mark. Will the pointer keep moving right?",
      preset: { label: "Use the rule that adds a mark", returnLabel: "Use the rule that flips marks", before: "example = \"Flip bits\"", after: "example = \"Grow unary\"", interpretation: "The pointer writes a mark in blank box 3 and returns to box 2. With the flip rule it continued to box 4. These saved examples use their own starting tapes." },
      figure: { kind: "line", title: "Pointer position on the tape", series: ["head"], ceiling: 4 },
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
      challenge: "Jump to the tape extension. When do the stored bytes begin to match?",
      preset: { label: "Inspect the extension", returnLabel: "Inspect the opening moves", cell: 1, before: "start = 1", after: "start = 52", interpretation: "The memory fingerprints start matching at transition 55, immediately after the extension boundary at transition 54." },
      figure: { kind: "sequence", title: "When the two memory snapshots match", xLabel: "Observation in this window", series: ["page hashes"] },
      source: new URL('../../voxel-replay/evidence/pocket-tape-resume/replay.json', import.meta.url).href,
      cells: [
        { title: 'Inspect the saved boundary facts', note: 'These entries report the conditions at the edge. The transition list then records the continuation comparison.', code: `print("Boundary records:", len(record["boundaries"]))
print(record["boundaries"][0])
steps = record["transitions"]
print("Compared transitions:", len(steps))` },
        { title: 'Compare logical head and physical hashes', note: 'The saved head identifies the logical position. Page hashes cover the physical state of each run, including its tape allocation.', code: `start = 1
count = 8
window = steps[start - 1:start - 1 + count]
timeline(head=[step["head"] for step in window],
         page_hashes=["Same" if s["short_sha256"] == s["wide_sha256"]
                      else "Different" for s in window])
print(f"Transitions {start}–{start + len(window) - 1}")` },
      ],
    },
  ] },
];

export const replayLessons = replayGroups.flatMap((group) => group.lessons);
