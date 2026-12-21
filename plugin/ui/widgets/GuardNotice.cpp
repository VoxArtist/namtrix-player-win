#include "GuardNotice.h"

#include <cmath>

#include "core/Fonts.h"
#include "core/Help.h"
#include "core/Paint.h"
#include "core/Theme.h"

namespace t3k::ui {

namespace {
constexpr float kFontPx = 12;
constexpr float kWidestDb = -88;
const juce::Colour kRed{0xffb3261e}, kAmber{0xffffb300};

int widthOf(const juce::String& text) {
  return static_cast<int>(std::ceil(Fonts::width(Fonts::sans(kFontPx, true), text))) + 2 * GuardNotice::kPadX;
}
}  // namespace

juce::String GuardNotice::sentence(State state, float overDb) {
  switch (state) {
    case State::muted: return "Muted: too loud. Turn down In or Gain.";
    case State::mayBurst: return "Input too loud: may burst. Turn down In.";
    case State::compressed: {
      // Whole dB; under one, tenths, so it never reads "-0 dB".
      const float db = std::abs(overDb);
      const auto reading = db < 0.95f ? juce::String(std::max(0.1f, db), 1) : juce::String(juce::roundToInt(db));
      return "Input too loud: being compressed. Turn down In.  -" + reading + " dB";
    }
    case State::none: break;
  }
  return {};
}

juce::String GuardNotice::mark(State state) {
  return state == State::none ? "" : state == State::muted ? "Muted: too loud" : "Input hot";
}

GuardNotice::GuardNotice(MeterStore& meters, std::string blockId, Form form)
    : meters_(meters), blockId_(std::move(blockId)), form_(form) {
  // On the card it is something to point at for the hint; on a tile it must
  // not get in the way of opening or dragging the block.
  setInterceptsMouseClicks(form == Form::sentence, false);
  setVisible(false);
  meters_.addListener(this);
  readMeters();
}

GuardNotice::~GuardNotice() { meters_.removeListener(this); }

void GuardNotice::setArea(juce::Rectangle<int> area) {
  area_ = area;
  layout();
}

juce::String GuardNotice::text() const {
  return form_ == Form::sentence && fits_ ? sentence(state_, overDb_) : mark(state_);
}

void GuardNotice::meterChanged(const juce::String& id) {
  if (id == MeterStore::blockNoticeId(blockId_)) readMeters();
}

void GuardNotice::readMeters() {
  if (meters_.muted(blockId_)) {
    muted_ = true;
    endMuted_.cancel();
  } else if (muted_ && !endMuted_.pending()) {
    endMuted_.start(kLingerMs, [this] {
      muted_ = false;
      sync();
    });
  }

  if (const auto over = meters_.inputOver(blockId_); over.db > 0) {
    const auto now = juce::Time::getMillisecondCounter();
    if (!over_ || over.db > overDb_ || now - readingAt_ >= static_cast<juce::uint32>(kReadingMs)) {
      overDb_ = over.db;
      readingAt_ = now;
    }
    over_ = true;
    capped_ = over.capped;
    endOver_.start(kLingerMs, [this] {
      over_ = false;
      sync();
    });
  }
  sync();
}

void GuardNotice::sync() {
  const auto next = muted_              ? State::muted
                    : !over_            ? State::none
                    : capped_           ? State::compressed
                                        : State::mayBurst;
  if (next != state_) {
    const bool appeared = state_ == State::none || next == State::muted;
    state_ = next;
    setTitle(sentence(next, overDb_));
    setHelpText(next == State::compressed || next == State::mayBurst ? help::text(help::Key::inputTooLoud)
                                                                     : juce::String());
    setVisible(next != State::none);
    layout();
    if (appeared && form_ == Form::sentence && isShowing()) help::announce(sentence(next, overDb_));
  }
  repaint();
}

// Sized for the widest reading, so the box holds still while the dB change.
void GuardNotice::layout() {
  const int full = widthOf(sentence(state_, kWidestDb));
  fits_ = area_.getWidth() >= full;
  const int width = form_ == Form::sentence && fits_ ? full : widthOf(mark(state_));
  setBounds(area_.withWidth(std::min(width, area_.getWidth())));
}

void GuardNotice::paint(juce::Graphics& g) {
  const bool red = state_ == State::muted;
  paint::fill(g, getLocalBounds().toFloat(), 4, red ? kRed : kAmber);
  paint::text(g, text(), getLocalBounds().reduced(kPadX - 1, 0), Fonts::sans(kFontPx, true),
              red ? theme::kWhite : theme::kBlack, juce::Justification::centred);
}

}  // namespace t3k::ui
