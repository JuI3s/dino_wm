# Stage 1: Feedback on analytic dynamics

Run `python -m examples.feedback --gain 1.0` and repeat with `--gain 0.7`.
Install the dependencies in `examples/requirements.txt` first.

The example uses the repository CEM planner with a 2D integrator, not a
learned world model. Compare open-loop execution, replanning every five
actions, replanning every action, and the existing trajectory cost.
Report success, action count, replan count, and total planning time.
The physical action limits and total inference work differ.

The integration changes respect the requested MPC execution interval,
allow disabling simulator evaluation of inner CEM plans, reset MPC state
between calls, and expose a Wall action-gain perturbation.
No pretrained-task performance is claimed by this stage.
