// NAMTRIX: what the two parametric safety stages (ParametricGuard.h) are doing
// to a block, so neither works silently. Amber while the input is over the
// input cap's ceiling (being turned down, or, with the cap off, not), red while
// the output guard mutes the block; red wins. Stays a little longer than its
// cause, so a short peak can still be read and nothing flickers. The block card
// shows the sentence, a gallery tile the short mark; a card too narrow for the
// sentence falls back to the mark.
#pragma once

#include <juce_gui_basics/juce_gui_basics.h>

#include "core/DelayedCall.h"
#include "services/MeterStore.h"

namespace t3k::ui {

class GuardNotice : public juce::Component, private MeterStore::Listener {
public:
  enum class Form { sentence, mark };
  enum class State { none, compressed, mayBurst, muted };

  static constexpr int kHeight = 22;
  static constexpr int kPadX = 8;
  static constexpr int kLingerMs = 2000;
  // The dB reading rises at once and falls at most this often.
  static constexpr int kReadingMs = 500;

  GuardNotice(MeterStore& meters, std::string blockId, Form form);
  ~GuardNotice() override;

  // Where it may go: it starts at the left edge and is as wide as its text.
  void setArea(juce::Rectangle<int> area);

  State state() const { return state_; }
  // The text on screen.
  juce::String text() const;
  static juce::String sentence(State state, float overDb);
  static juce::String mark(State state);

  void paint(juce::Graphics& g) override;

private:
  void meterChanged(const juce::String& id) override;
  void readMeters();
  void sync();
  void layout();

  MeterStore& meters_;
  const std::string blockId_;
  const Form form_;
  juce::Rectangle<int> area_;
  State state_ = State::none;
  bool muted_ = false, over_ = false, capped_ = true, fits_ = true;
  float overDb_ = 0;
  juce::uint32 readingAt_ = 0;
  DelayedCall endMuted_, endOver_;
};

}  // namespace t3k::ui
