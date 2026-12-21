#pragma once
// NAMTRIX: the two safety stages around a parametric NAM block's model.
//
// A parametric model can burst (output tens of dB above anything it was
// trained to produce, or not finite at all) when it is driven louder than its
// training recordings, mostly near the ends of its knobs. It has no feedback,
// so it recovers by itself once the loud input has left its memory.
//
//  - ParametricInputCap, just before the model: turns the input down so it
//    never passes 0 dBFS, the top of the recordings it was trained on.
//  - ParametricOutputGuard, just after it: mutes the block while the model's
//    output is above anything a recording can hold.
//
// Neither adds latency, and both leave a signal under their limit bit
// identical. Audio thread only, apart from prepare() / reset(), which run
// under the chain lock. Snapshot captures never pass through either.

#include <algorithm>
#include <array>
#include <cmath>

// Neither stage lets one of these through: a value that isn't finite, or one
// so large (+120 dBFS) that gain further down the chain could make it so. It
// would stay in every filter it reached for good.
inline bool isUsableSample(float x) { return std::abs(x) <= 1.0e6f; }  // false for NaN

class ParametricInputCap {
public:
  static constexpr float kCeiling = 1.0f;  // 0 dBFS
  static constexpr double kHoldSeconds = 0.025;
  static constexpr double kReleaseSeconds = 0.1;

  void prepare(double sampleRate) {
    decay = static_cast<float>(std::exp(-1.0 / (kReleaseSeconds * sampleRate)));
    hold = static_cast<int>(std::lround(kHoldSeconds * sampleRate));
    reset();
  }
  void reset() { states.fill({}); }

  // Instant attack, short hold, slow release: the sample that passes the
  // ceiling lands on it, and the level then stays down until the peaks have
  // stopped for a cycle of the lowest note. So only the first peak is
  // flattened, and a held note is turned down whole. Switched off, the level
  // glides back up and stays there. Each channel has its own gain: with two
  // voices they are two separate signals.
  // Returns how far the input passed the ceiling, as a gain (1 = it didn't):
  // the most the cap took off, or, switched off, what it would have.
  float process(float* const* channels, int numChannels, int numSamples, bool enabled) {
    float over = 1.0f;
    for (int ch = 0; ch < std::min(numChannels, static_cast<int>(states.size())); ++ch) {
      float* const x = channels[ch];
      State s = states[static_cast<size_t>(ch)];
      for (int i = 0; i < numSamples; ++i) {
        if (!isUsableSample(x[i])) x[i] = 0.0f;
        if (s.holdLeft > 0) {
          --s.holdLeft;
        } else if (s.cut > 0.0f) {
          s.cut = s.cut > kUncut ? s.cut * decay : 0.0f;
        }
        const float level = std::abs(x[i]);
        if (enabled) {
          const float out = level * (1.0f - s.cut);
          if (out > kCeiling) s.cut = 1.0f - kCeiling / level;
          if (s.cut > 0.0f && out > kNearCeiling) s.holdLeft = hold;
        }
        if (level > kCeiling) over = std::max(over, enabled ? 1.0f / (1.0f - s.cut) : level);
        x[i] *= 1.0f - s.cut;
      }
      states[static_cast<size_t>(ch)] = s;
    }
    return over;
  }

private:
  static constexpr float kUncut = 1.0e-4f;        // close enough to end the release
  static constexpr float kNearCeiling = 0.9f;     // still peaking: keep holding
  struct State {
    // How much is taken off (0 = none), not the gain itself: a gain creeping
    // up to 1 in float steps stalls just short of it.
    float cut = 0.0f;
    int holdLeft = 0;
  };
  std::array<State, 2> states{};
  float decay = 0.0f;
  int hold = 0;
};

class ParametricOutputGuard {
public:
  static constexpr float kLimit = 1.41253754f;  // +3 dBFS
  static constexpr double kFadeOutSeconds = 0.001;
  static constexpr double kFadeInSeconds = 0.05;
  // Quiet time before the block comes back. It doubles on each burst that
  // follows within kCalmSeconds of the last one, so a riff that keeps
  // bursting stays muted instead of stuttering.
  static constexpr double kHoldSeconds = 0.25;
  static constexpr double kMaxHoldSeconds = 1.0;
  static constexpr double kCalmSeconds = 2.0;

  void prepare(double sampleRate) {
    const auto samples = [sampleRate](double seconds) {
      return std::max(1, static_cast<int>(std::lround(seconds * sampleRate)));
    };
    fadeOutStep = 1.0f / static_cast<float>(samples(kFadeOutSeconds));
    fadeInStep = 1.0f / static_cast<float>(samples(kFadeInSeconds));
    baseHold = samples(kHoldSeconds);
    maxHold = samples(kMaxHoldSeconds);
    calm = samples(kCalmSeconds);
    reset();
  }
  void reset() {
    gain = 1.0f;
    holdLeft = calmLeft = 0;
    hold = baseHold;
  }

  // The channels mute together. Unusable samples are removed even with the
  // guard off.
  void process(float* const* channels, int numChannels, int numSamples, bool enabled) {
    if (!enabled) holdLeft = calmLeft = 0;
    for (int i = 0; i < numSamples; ++i) {
      bool burst = false;
      for (int ch = 0; ch < numChannels; ++ch) {
        float& x = channels[ch][i];
        if (!isUsableSample(x)) {
          x = 0.0f;
          burst = true;
        } else if (std::abs(x) > kLimit) {
          burst = true;
          if (enabled) x = std::copysign(kLimit, x);  // what the fade-out lets through
        }
      }

      if (enabled && burst) {
        if (holdLeft == 0)  // a new burst, not more of the current one
          hold = calmLeft > 0 ? std::min(hold * 2, maxHold) : baseHold;
        holdLeft = hold;
        calmLeft = calm;
      }
      if (holdLeft > 0) {
        --holdLeft;
        gain = std::max(0.0f, gain - fadeOutStep);
      } else {
        if (calmLeft > 0) --calmLeft;
        if (gain < 1.0f) gain = std::min(1.0f, gain + fadeInStep);
      }
      if (gain < 1.0f)
        for (int ch = 0; ch < numChannels; ++ch) channels[ch][i] *= gain;
    }
  }

  bool isMuting() const { return holdLeft > 0; }

private:
  float gain = 1.0f;
  float fadeOutStep = 1.0f, fadeInStep = 1.0f;
  int baseHold = 1, maxHold = 1, calm = 1;
  int hold = 1, holdLeft = 0, calmLeft = 0;
};
