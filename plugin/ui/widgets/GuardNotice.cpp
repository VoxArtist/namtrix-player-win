#include "GuardNotice.h"

#include <cmath>

#include "core/Fonts.h"
#include "core/Paint.h"
#include "core/Theme.h"

namespace t3k::ui {

namespace {
constexpr float kFontPx = 12;
constexpr const char* kFull = "Muted: too loud. Turn down In or Gain.";
constexpr const char* kShort = "Muted: too loud";
const juce::Colour kFill{0xffb3261e};

int widthOf(const char* text) {
  return static_cast<int>(std::ceil(Fonts::width(Fonts::sans(kFontPx, true), text))) + 2 * GuardNotice::kPadX;
}
}  // namespace

int GuardNotice::fullWidth() { return widthOf(kFull); }
int GuardNotice::shortWidth() { return widthOf(kShort); }

GuardNotice::GuardNotice(MeterStore& meters, std::string blockId) : meters_(meters), blockId_(std::move(blockId)) {
  setInterceptsMouseClicks(false, false);
  setTitle(kFull);
  setVisible(false);
  meters_.addListener(this);
  sync();
}

GuardNotice::~GuardNotice() { meters_.removeListener(this); }

void GuardNotice::meterChanged(const juce::String& id) {
  if (id == MeterStore::blockMutedId(blockId_)) sync();
}

void GuardNotice::sync() {
  if (meters_.muted(blockId_)) {
    hide_.cancel();
    if (isVisible()) return;
    setVisible(true);
    if (isShowing())
      juce::AccessibilityHandler::postAnnouncement(kFull, juce::AccessibilityHandler::AnnouncementPriority::medium);
  } else if (isVisible()) {
    hide_.start(kLingerMs, [this] { setVisible(false); });
  }
}

void GuardNotice::paint(juce::Graphics& g) {
  paint::fill(g, getLocalBounds().toFloat(), 4, kFill);
  paint::text(g, getWidth() >= fullWidth() ? kFull : kShort, getLocalBounds().reduced(kPadX - 1, 0),
              Fonts::sans(kFontPx, true), theme::kWhite, juce::Justification::centred);
}

}  // namespace t3k::ui
