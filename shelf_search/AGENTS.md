# Shelf planner engineering

Maintain SO-101 and KUKA together. For each change, check how the same task is handled by both robots and test both implementations when the change applies to both. Record any real differences in model or behavior that prevent reuse.

- Keep search, budgets, action ordering, and replay accounting independent of the arm. Use the existing environment and proposal interfaces. Share mathematical operations under `robots/` once their input and output semantics agree. Express different limits and transforms as data when possible. Keep physical control, grasp calibration, payload conventions, and model-specific collision policies in robot adapters.
- Profile a representative search before optimizing. Use C++ for measured hot loops and small explicit bindings with validated shape, type, and lifetime. Prefer caller-owned or RAII scratch storage with capacity reuse. Refresh live world state on every query. Rebuild topology-dependent caches when the model changes. Test warm reuse, growth, and invalidation. Never trade away a contact or a trajectory check for speed.
- Preserve a reference implementation for differential tests. Check proposal order, candidate grasps, commands, contacts, successor state, and independent replay. Report physical stepping separately from geometric checks and whole-search time. Give the scope of allocation checks, including what they cannot measure.
- See [the guide](../docs/shelf-search.md) for build commands, test coverage and robot-specific exceptions.
