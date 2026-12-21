// The knob row for a parametric NAM model: one knob per control the model
// declares for itself (ConcatWaveNet / HyperWaveNet / ConcatLSTM). Snapshot
// models declare none and the row builds empty, so owners can hold one
// unconditionally and ask it for its height.
//
// Values are in each knob's own units -- the numbers printed on the real
// faceplate -- while Knob works in normalised 0..1, so every knob converts on
// the way out. What it reads is separate: a model often covers only part of
// the real dial (say 1.5-8.5), and by default such a knob still reads a full
// 1-10 (UiPrefs::kFullKnobDials, in Plugin Settings). Only the numbers shown
// change, never the value sent to the model.
#pragma once

#include <juce_gui_basics/juce_gui_basics.h>

#include <memory>
#include <string>
#include <vector>

#include "core/KnobScale.h"
#include "model/ChainState.h"
#include "services/ChainStore.h"
#include "services/UiPrefs.h"
#include "widgets/Knob.h"

namespace t3k::ui {

class NamParamKnobs : public juce::Component, private UiPrefs::Listener {
public:
  // Cell width bounds. Cells narrow to keep every knob on one row, because the
  // card is pinned at its Figma height and a second row would crowd out the
  // tone's title. Below the floor a label has no usable room, so the row
  // wraps instead.
  static constexpr int kCellWidth = 76;
  static constexpr int kMinCellWidth = 56;
  static constexpr int kRowGap = 4;

  NamParamKnobs(ChainStore& chain, UiPrefs& prefs, std::string blockId);
  ~NamParamKnobs() override;

  // The numbers a continuous knob reads at its two ends. With `fullDial`, a
  // knob covering most of an amp dial reads 1-10 (0-10 if it starts at 0).
  // Anything that isn't an amp dial (a 0-1 blend, dB, Hz) keeps its own range.
  static juce::Range<float> dialRange(const NamParamSpec& spec, bool fullDial);

  // Rebuild for a new model, or follow a chain resync for the same one.
  // Knobs are rebuilt only when the set of controls changes; a resync for the
  // same model just pushes values, so it cannot fight a drag.
  void setModel(const std::vector<NamParamSpec>& specs, const std::vector<float>& values);

  bool isEmpty() const { return specs_.empty(); }
  int preferredHeight(int width) const;

  void resized() override;

private:
  struct Entry {
    NamParamSpec spec;
    std::unique_ptr<Knob> knob;
    // Knob::Options holds a bare pointer to its scale, so the scale has to
    // outlive the knob.
    std::unique_ptr<KnobScale> scale;
    bool dragging = false;
  };

  // Labels are fitted to a cell width, and a Knob's label is fixed at
  // construction, so the knobs are (re)built for a specific width.
  void build(int cellWidth);
  void prefChanged(const juce::String& key) override;
  KnobScale dialScale(const NamParamSpec& spec) const;
  void pushValues();
  bool anyDragging() const;
  int cellWidthFor(int width) const;
  int perRowFor(int width) const;

  ChainStore& chain_;
  UiPrefs& prefs_;
  std::string blockId_;
  std::vector<NamParamSpec> specs_;
  std::vector<float> values_;
  std::vector<std::unique_ptr<Entry>> entries_;
  int builtCellWidth_ = 0;
};

}  // namespace t3k::ui
