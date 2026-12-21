# Parametric safety: Input Cap and Output Guard

A parametric NAM model can burst: driven louder than the recordings it was
trained on, mostly near the ends of its knobs, its output can jump tens of dB
or stop being finite. It has no feedback, so it recovers once the loud input
has left its memory (0.13 s for the ENGL E9 models). Two stages around the model deal with it.
Both live in [`ParametricGuard.h`](../include/ParametricGuard.h), run only for
parametric models, add no latency, and leave a signal under their limit bit
identical. Snapshot captures never pass through them.

| | Input Cap | Output Guard |
|---|---|---|
| Where | after In, EQ PRE and calibration, just before the model | just after the model, before normalization |
| Limit | 0 dBFS, the top of a recording | +3 dBFS |
| Acts by | turning the input down: instant attack, 25 ms hold, 100 ms release | muting the block: 1 ms fade out, back 0.25 s after the last burst |
| Channels | each voice on its own | both together |
| Setting | `parametricInputCap`, a host parameter saved with the project (it changes the sound of a pushed input) and a machine default for new instances | `parametricOutputGuard` in the machine's settings file, never in projects or presets, so nobody else's project can switch it off |
| Default | on, also for projects saved before it existed | on |

- **Repeated bursts:** each burst within 2 s of the last doubles the guard's
  quiet time, up to 1 s, so a riff that keeps bursting stays muted instead of
  stuttering.
- **Unusable values** (not finite, or above +120 dBFS) are replaced by silence
  in both stages even with the settings off. They would stay in every filter
  downstream for good.
- **Notice:** neither stage works silently (`GuardNotice`, on the card and the
  tile; red wins over amber; both stay 2 s after their cause):
  - amber, input over 0 dBFS at the cap: "Input too loud: being compressed.
    Turn down In." with the dB taken off, or "may burst" with the cap off. On
    the tile, "Input hot".
  - red, the guard is muting the block.

  `getMeterLevels` carries them per block as `inputOver` (dB, the largest since
  the last poll), `inputCapped` and `muted`.

## Why turn down instead of clipping

Measured on 2026-12-21 with ENGL E9 epoch 46 (knobs 1.5-8.5), 2 s of the
loudest playing in the DI, 256 knob corners and 64 random settings. Settings
of 320 whose output passed +6 dBFS:

| Input pushed by | No cap | Clipped at 0 dBFS | Turned down |
|---|---|---|---|
| +6 dB | 181 | 122 | 2 |
| +12 dB | not run | 201 | 24 |

Clipping keeps the average level high, which is what drives these models out
of range, and it distorts clean sounds. The guard is there for what is left.
One amp only: other models may behave differently.
