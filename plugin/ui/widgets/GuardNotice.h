// NAMTRIX: tells the user why a parametric block went silent. Shows while the
// output guard is muting the block (ParametricGuard.h) and a little longer, so
// a short mute can still be read. The block card shows the full sentence, a
// gallery tile the short one; a card too narrow for the sentence shortens it.
#pragma once

#include <juce_gui_basics/juce_gui_basics.h>

#include "core/DelayedCall.h"
#include "services/MeterStore.h"

namespace t3k::ui {

class GuardNotice : public juce::Component, private MeterStore::Listener {
public:
  static constexpr int kHeight = 22;
  static constexpr int kPadX = 8;
  static constexpr int kLingerMs = 2000;

  GuardNotice(MeterStore& meters, std::string blockId);
  ~GuardNotice() override;

  // Width of the whole sentence / the short form, padding included.
  static int fullWidth();
  static int shortWidth();

  void paint(juce::Graphics& g) override;

private:
  void meterChanged(const juce::String& id) override;
  void sync();

  MeterStore& meters_;
  const std::string blockId_;
  DelayedCall hide_;
};

}  // namespace t3k::ui
