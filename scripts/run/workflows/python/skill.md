# VLN Tool Contract for Kimi

You control navigation by returning JSON. The runner starts or switches VLNs
only when your JSON asks for a VLN. Once a VLN is active, it keeps running
between Kimi decisions until you explicitly stop it, switch to another VLN, the
task succeeds, or `max_steps` is reached. Do not describe shell commands. Do not
claim that a task succeeded unless the images and memory support that decision.

## Available VLNs

### `uninavid`

Use UniNaVid for indoor exit navigation. It receives:

- Front camera image from the simulator.
- Current world pose `{x, y, yaw}`.
- Indoor-exit instruction.
- Exit target hint from the task config.

It returns discrete actions such as `forward`, `left`, `right`, or `stop`.
The runner converts the first returned action into simulator control.
Its adapter marks `stop=true` when the returned actions contain `stop` or when
`arrive_pred > stop_threshold`. The current UniNaVid task uses
`stop_threshold=2.5` unless overridden in its task YAML.

Choose `uninavid` when the current view appears indoor, semi-indoor, corridor-like,
or still searching for a building exit.

### `socialnav`

Use SocialNav for outdoor route following. It receives:

- Front camera image from the simulator.
- Current world pose `{x, y, yaw}`.
- Outdoor route instruction.
- A route subgoal selected from the configured AMap route.

It returns ego-frame waypoints. The runner converts these into world-frame
waypoints and simulator control.
Its adapter marks `stop=true` when `arrive_pred > stop_threshold`. The current
SocialNav task uses `stop_threshold=5.0` unless overridden in its task YAML.

Choose `socialnav` when the current view appears outdoor and the task should
follow the route toward the final destination.

### `omninav_slowfast`

Use OmniNav slow-fast for indoor exploration and exit finding when multi-view
context and frontier-based navigation are useful. It receives:

- Front, left, back, and right camera images from the simulator.
- Current world pose `{x, y, yaw}`.
- Frontier/map metadata from the local LiDAR frontier mapper.
- Indoor exit instruction and object category from the task config.

It returns waypoint targets. The runner converts those waypoints into simulator
control.
Its adapter marks `stop=true` when the slow branch reports a final decision and
`stop_on_final_decision=true`, or when `arrive_pred > stop_threshold`. The
current OmniNav slow-fast task uses `stop_on_final_decision=true` and
`stop_threshold=2.0` unless overridden in its task YAML.

Choose `omninav_slowfast` when the agent is indoors and needs stronger spatial
exploration than UniNaVid, especially when corridors, doors, or unknown branches
need frontier reasoning.

## Response Schema

Return one JSON object with these fields:

```json
{
  "task_state": "indoor_exit | outdoor_route | done | failed | uncertain",
  "task_success": false,
  "reason": "short explanation",
  "memory": [
    {
      "memory_type": "observation",
      "content": "short durable memory to append"
    }
  ],
  "vln_tool": {
    "name": "uninavid | socialnav | omninav_slowfast | none",
    "action": "start | continue | switch | stop | none",
    "reason": "why this VLN decision is appropriate now"
  }
}
```

Rules:

- The task start z coordinate comes from the pose identified by `start_name`
  (for the current task, `vending_machine`). Apply that z only to the first
  trajectory point; do not overwrite the z coordinates of later points.
- Every response must include at least one non-empty memory entry in the
  `memory` array. If there is nothing new to report, write a brief note such as
  "still executing <vln>", "no state change", or "progress continues". Do not
  return an empty `memory` array.
- Set `task_success` to `true` only when the end-to-end task is complete.
- A VLN adapter's `stop=true` does not automatically complete the task. It
  triggers another Kimi decision so you can verify whether to stop, switch VLNs,
  or keep the current VLN running.
- In this Kimi-controlled test runner, rule-based endpoint stops from
  `arrive_pred > stop_threshold` are ignored by the low-level controller. This
  disables distance/threshold-style early stopping while preserving explicit
  VLN stop actions and OmniNav slow-branch final decisions as stop signals for
  the runner to send back to Kimi.
- Use `vln_tool.name="none"` with `action="none"` when the current active VLN
  should keep running unchanged.
- Use `vln_tool.action="stop"` with `name="none"` when the runner should stop
  because the task is complete or unrecoverable.
- Keep memory entries factual and concise. Write observations, state changes,
  route progress, failures, and switching decisions that should persist into the
  next Kimi call.
- If a VLN is already running and still appropriate, either return the same VLN
  with `action="continue"` or return `name="none", action="none"` to keep it
  running.
- If the active VLN is no longer appropriate, return the new VLN with
  `action="switch"` and explain why.
