# Local tracker-cost patch

Based on the crates.io wgpu-core 30.0.1 release archive; upstream licenses are retained.

wgpu-core sizes its per-pass usage scopes and compute-pass intermediate trackers to the device's
high-water resource index (`TrackerIndexAllocator::size` never shrinks). Upstream reset a pooled
scope by truncating its tables, so every compute or render pass rewrote tables proportional to
every buffer and texture ever alive at once, and every compute pass also allocated, filled and
dropped a fresh intermediate `Tracker` of the same size. On Lenko the live buffer count grows from
about 5k after open to 28k+ over a long editing session, so the fixed CPU cost of each pass grew
with session age and was paid 30–120 times per stroke frame.

The patch keeps behavior identical and changes only the reset cost:

- `ResourceMetadata::clear` resets only the entries that became owned since the last clear
  (a `touched` list, bounded by the table size; a never-cleared long-lived tracker overflows to
  the old bitset scan) and keeps table length.
- `BufferUsageScope::clear` / `TextureUsageScope::clear` keep their state tables sized. Entries
  outside the ownership bitset are never read; inserts overwrite them (upstream already leaves
  such stale entries after `set_and_remove_from_usage_scope_sparse`).
- Compute passes take their intermediate `Tracker` from a small device pool and return it after
  its barriers are recorded (`Device::take_intermediate_tracker` / `return_intermediate_tracker`).
- On Metal, a compute pass is recorded inline in the encoder's open command buffer when the
  encoder has no discarded surfaces yet (a compute pass cannot create one). Upstream closed the
  current command buffer, opened one for the pass body and another "Pre Pass" buffer for its
  barriers. Metal HAL barriers are no-ops and wgpu-hal uses Metal's tracked hazard mode, so that
  buffer only ever carried discard fixups; each pass paid two extra Metal command buffers.
  The tracker merge (`insert_barriers_from_tracker`) still runs, so resource lifetimes and state
  are unchanged. Other backends and encoders with discards keep the upstream path.

- A compute pass with timestamp writes closes that native command buffer after its tracker
  merge, before a following query resolve. The resource hazard fast path stays inline and
  no empty "Pre Pass" buffer is added. On Neko, resolving reused counter slots in the same
  inline buffer returned old complete timestamp pairs (1,838 of 18,218 samples, all the
  same slot, often a different kernel). Closing after timed writes gave 16,709 fresh
  samples over 16,517 slot reuses with zero duplicate/invalid pairs. Untimed passes keep
  the original inline behavior. The production regression oracle is
  `scripts/analyze-blur-below-journey.py --check-gpu-timestamp-freshness` on the signed
  `LaunchTests/testIPadBlurSessionScrub` frame-phase/GPU-pass trace. See B39 handoff
  raw `20261013-025516-96133` (fails) and `20261013-031430-16214` (passes).

- On Metal, consecutive compute passes with no command between them are encoded as one pass
  (`merge_inline_compute_passes` in `command/mod.rs`) when they hold only bind, pipeline,
  dispatch and debug-marker commands and no timestamp writes. Metal's tracked hazard mode orders
  dependent dispatches inside one serial encoder as across encoders, and wgpu-core validates
  usage per dispatch, so the merged pass records the same work without a new Metal compute
  encoder, binder, usage scope and tracker merge per pass. Mac M1 Pro: 2.3 µs → 0.6 µs per
  consecutive pass (one more dispatch in an open pass costs 0.2–0.3 µs). Reproducers:
  `consecutive_compute_passes_cost_about_one_dispatch` and
  `consecutive_compute_passes_keep_dependent_order_and_dynamic_offsets` in
  `wgpu_tracker_cost_tests`.

Evidence (Mac, 120-round Lenko layer-pressure journey, stroke-frame CPU per frame, 2 runs each):
upstream 4.6 / 5.6–5.8 / 6.7–6.8 ms at <80 / 80–159 / ≥160 layers above; patched 3.9–4.0 /
4.8–4.9 / 5.3–5.7 ms; late-session drop ratio 11% → 5–6%. Reproducers:
`trackpaint-shared-gpu-wgpu` `wgpu_tracker_cost_tests` (upstream fails the per-pass cost test with
+40 µs per pass at 40k resident buffers).

Remove this patch when upstream resets trackers sparsely and skips empty Metal pre-pass buffers.
