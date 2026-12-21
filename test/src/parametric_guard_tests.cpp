// NAMTRIX: the input cap and output guard around a parametric model
// (ParametricGuard.h), on their own and inside the chain.
#include "NAM/get_dsp.h"
#include "NamEngine.h"
#include "ParametricGuard.h"
#include "chain_test_helpers.h"
#include "json.hpp"

#include <cmath>
#include <filesystem>
#include <functional>
#include <limits>

namespace {

constexpr int kBlock = 512;
constexpr const char* kParametric = "parametric-concat-test.nam";
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

int ms(double milliseconds) { return static_cast<int>(milliseconds * kFs / 1000.0); }

float peakOf(const std::vector<float>& v, int from = 0, int to = -1) {
  float peak = 0.0f;
  const int end = to < 0 ? static_cast<int>(v.size()) : to;
  for (int i = from; i < end; ++i) peak = std::max(peak, std::abs(v[static_cast<size_t>(i)]));
  return peak;
}

bool allFinite(const std::vector<float>& v) {
  return std::all_of(v.begin(), v.end(), [](float s) { return std::isfinite(s); });
}

// Runs one channel through a stage in blocks of `block`.
template <typename Stage>
std::vector<float> run(Stage& stage, std::vector<float> x, bool enabled, int block = kBlock) {
  for (int at = 0; at < static_cast<int>(x.size()); at += block) {
    float* channels[] = {x.data() + at};
    stage.process(channels, 1, std::min(block, static_cast<int>(x.size()) - at), enabled);
  }
  return x;
}

template <typename Stage>
Stage prepared() {
  Stage stage;
  stage.prepare(kFs);
  return stage;
}

TEST(ParametricInputCapTest, LeavesNormalPlayingBitIdentical) {
  auto cap = prepared<ParametricInputCap>();
  const auto in = makeNoise(48000, 1, 1.0f);
  EXPECT_EQ(run(cap, in, true), in);
}

TEST(ParametricInputCapTest, NeverPassesTheCeiling) {
  for (const float gain : {1.1f, 4.0f, 250.0f}) {
    auto cap = prepared<ParametricInputCap>();
    EXPECT_LE(peakOf(run(cap, makeNoise(48000, 2, gain), true)), ParametricInputCap::kCeiling + 1e-4f);
  }
}

// The reason for turning down instead of clipping: a pushed clean note stays
// a clean note. Third harmonic, past the first peaks.
TEST(ParametricInputCapTest, TurnsDownInsteadOfClipping) {
  auto cap = prepared<ParametricInputCap>();
  const auto in = makeSine(48000, 200.0, 4.0f);  // +12 dBFS
  const auto out = run(cap, in, true);
  auto clipped = in;
  for (auto& s : clipped) s = std::clamp(s, -1.0f, 1.0f);
  const auto thirdHarmonic = [](const std::vector<float>& x) {
    return db(goertzelPower(x.data() + 24000, 24000, 600.0)) - db(goertzelPower(x.data() + 24000, 24000, 200.0));
  };
  EXPECT_LT(thirdHarmonic(out), -60.0);
  EXPECT_GT(thirdHarmonic(clipped), -15.0);
}

TEST(ParametricInputCapTest, LetsGoAfterTheLoudPart) {
  auto cap = prepared<ParametricInputCap>();
  run(cap, makeNoise(4800, 3, 8.0f), true);
  run(cap, makeNoise(ms(1500), 4, 0.1f), true);
  const auto in = makeNoise(4800, 5, 0.5f);
  EXPECT_EQ(run(cap, in, true), in);
}

TEST(ParametricInputCapTest, OffPassesLoudInputButStillDropsNaN) {
  auto cap = prepared<ParametricInputCap>();
  auto in = makeNoise(4800, 6, 8.0f);
  EXPECT_EQ(run(cap, in, false), in);
  in[100] = kNaN;
  in[200] = std::numeric_limits<float>::infinity();
  const auto out = run(cap, in, false);
  EXPECT_EQ(out[100], 0.0f);
  EXPECT_EQ(out[200], 0.0f);
  EXPECT_EQ(out[300], in[300]);
}

TEST(ParametricInputCapTest, ReportsHowFarTheInputWentOver) {
  const auto overDb = [](float amplitude, bool enabled) {
    auto cap = prepared<ParametricInputCap>();
    auto x = makeSine(4800, 1000.0, amplitude);
    float* channels[] = {x.data()};
    return 20.0f * std::log10(cap.process(channels, 1, 4800, enabled));
  };
  EXPECT_EQ(overDb(0.99f, true), 0.0f);
  EXPECT_EQ(overDb(0.99f, false), 0.0f);
  EXPECT_NEAR(overDb(4.0f, true), 12.04f, 0.05f);
  EXPECT_NEAR(overDb(4.0f, false), 12.04f, 0.05f);
}

TEST(ParametricOutputGuardTest, LeavesNormalOutputBitIdentical) {
  auto guard = prepared<ParametricOutputGuard>();
  const auto in = makeNoise(48000, 7, 1.4f);  // just under +3 dBFS
  EXPECT_EQ(run(guard, in, true), in);
  EXPECT_FALSE(guard.isMuting());
}

TEST(ParametricOutputGuardTest, MutesABurstAndComesBack) {
  auto guard = prepared<ParametricOutputGuard>();
  auto in = makeNoise(48000, 8, 0.3f);
  const int start = 10000, end = 12000;
  for (int i = start; i < end; ++i) in[static_cast<size_t>(i)] *= 4000.0f;  // about +60 dBFS
  const auto out = run(guard, in, true);

  EXPECT_LE(peakOf(out), ParametricOutputGuard::kLimit);
  EXPECT_EQ(peakOf(out, start + ms(1.5), end + ms(240)), 0.0f);  // silent within 1.5 ms
  for (int i = end + ms(310); i < 48000; ++i)
    ASSERT_EQ(out[static_cast<size_t>(i)], in[static_cast<size_t>(i)]) << i;
}

// Bursts 0.4 s apart would each let the sound back in for a moment.
TEST(ParametricOutputGuardTest, RepeatedBurstsStayMuted) {
  auto guard = prepared<ParametricOutputGuard>();
  auto in = makeNoise(4 * 48000, 9, 0.3f);
  for (int at = 1000; at < 3 * 48000; at += ms(400)) in[static_cast<size_t>(at)] = 50.0f;
  const auto out = run(guard, in, true);
  EXPECT_GT(peakOf(out, 1000 + ms(300), 1000 + ms(400)), 0.1f);  // back after the first
  EXPECT_EQ(peakOf(out, 1000 + ms(810), 3 * 48000), 0.0f);       // not after the third
}

TEST(ParametricOutputGuardTest, ChannelsMuteTogether) {
  auto guard = prepared<ParametricOutputGuard>();
  auto left = makeNoise(4800, 10, 0.3f), right = makeNoise(4800, 11, 0.3f);
  left[1000] = 30.0f;
  float* channels[] = {left.data(), right.data()};
  guard.process(channels, 2, 4800, true);
  EXPECT_EQ(peakOf(right, 1000 + ms(1.5)), 0.0f);
  EXPECT_TRUE(guard.isMuting());
}

TEST(ParametricOutputGuardTest, OffPassesBurstsButStillRemovesNaN) {
  auto guard = prepared<ParametricOutputGuard>();
  auto in = makeNoise(4800, 12, 100.0f);
  in[1000] = kNaN;
  const auto out = run(guard, in, false);
  EXPECT_EQ(out[1000], 0.0f);
  EXPECT_EQ(out[1001], in[1001]);
  EXPECT_TRUE(allFinite(out));
}

TEST(ParametricOutputGuardTest, SameResultAtAnyBlockSize) {
  auto in = makeNoise(48000, 13, 0.3f);
  for (int at : {5000, 5400, 22000}) in[static_cast<size_t>(at)] = 20.0f;
  auto a = prepared<ParametricOutputGuard>(), b = prepared<ParametricOutputGuard>();
  EXPECT_EQ(run(a, in, true, 64), run(b, in, true, 1024));
}

// Inside the chain.
class ParametricGuardChainTest : public ::testing::Test {
protected:
  void load(const char* file, const std::function<void(nlohmann::json&)>& edit = {}) {
    auto block = makeNamBlockTree("amp", 1, 100, file);
    if (edit) {
      auto model = nlohmann::json::parse(testFile(file).loadFileAsString().toStdString());
      edit(model);
      const std::string bytes = model.dump();
      block.getChildWithName("ModelCache")
          .getChild(0)
          .setProperty("data", juce::MemoryBlock(bytes.data(), bytes.size()), nullptr);
    }
    block.setProperty("normalize", false, nullptr);
    juce::ValueTree snapshot("ChainSnapshot"), chain("ChainBlocks");
    chain.appendChild(block, nullptr);
    snapshot.appendChild(chain, nullptr);
    proc = std::make_unique<ChainTestProcessor>();
    proc->restoreFromTree(snapshot);
    proc->setPlayConfigDetails(2, 2, kFs, kBlock);
    proc->prepareToPlay(kFs, kBlock);
    ASSERT_TRUE(waitForChainLoaded(*proc));
  }

  void set(bool cap, bool guard) {
    proc->parameters.getParameter("parametricInputCap")->setValueNotifyingHost(cap ? 1.0f : 0.0f);
    proc->setOutputGuardEnabled(guard, /*persist=*/false);
  }

  std::vector<float> play(const std::vector<float>& in) { return processStereo(*proc, in).first; }

  // One fresh rig per setting, so both hear exactly the same history.
  std::vector<float> outputWith(const char* file, bool on, const std::vector<float>& in) {
    load(file);
    set(on, on);
    // The fade-in after a load starts on the wall clock; let it finish, and
    // the filters behind it settle, before anything is compared.
    play(std::vector<float>(kBlock * 400, 0.0f));
    return play(in);
  }

  bool blockMuted() const {
    return static_cast<bool>(proc->getMeterLevels()["blocks"]["amp"]["muted"]);
  }

  std::unique_ptr<ChainTestProcessor> proc;
};

TEST_F(ParametricGuardChainTest, SnapshotCapturesAreNeverTouched) {
  const auto loud = makeNoise(kBlock * 60, 20, 6.0f);
  const auto off = outputWith("a2-amp-test.nam", false, loud);
  const float peak = peakOf(off);
  EXPECT_GT(peak, 0.0f);
  EXPECT_LT(settledMaxChannelDiff(outputWith("a2-amp-test.nam", true, loud), off, 0), peak * 1e-5f);
}

// The exact check, with the model alone: no load timing anywhere in it.
TEST(ParametricGuardModelTest, NormalLevelIsBitIdenticalThroughBothStages) {
  const auto engineFor = [] {
    std::vector<std::unique_ptr<nam::DSP>> instances;
    instances.push_back(
        nam::get_dsp(std::filesystem::path(testFile(kParametric).getFullPathName().toStdString())));
    auto engine = std::make_unique<NamEngine>(std::move(instances), 1, 1);
    engine->prepare(kBlock);
    return engine;
  };
  auto plain = engineFor(), guarded = engineFor();
  ASSERT_TRUE(guarded->isParametric());
  auto cap = prepared<ParametricInputCap>();
  auto guard = prepared<ParametricOutputGuard>();
  const auto in = makeNoise(kBlock * 100, 25, 1.0f);
  juce::AudioBuffer<float> a(2, kBlock), b(2, kBlock);
  for (int at = 0; at < static_cast<int>(in.size()); at += kBlock) {
    for (int ch = 0; ch < 2; ++ch) {
      a.copyFrom(ch, 0, in.data() + at, kBlock);
      b.copyFrom(ch, 0, in.data() + at, kBlock);
    }
    plain->process(a);
    cap.process(b.getArrayOfWritePointers(), 1, kBlock, true);
    guarded->process(b);
    guard.process(b.getArrayOfWritePointers(), 2, kBlock, true);
    for (int ch = 0; ch < 2; ++ch)
      for (int i = 0; i < kBlock; ++i) ASSERT_EQ(a.getSample(ch, i), b.getSample(ch, i)) << at + i;
  }
}

TEST_F(ParametricGuardChainTest, ParametricBlockIsUnchangedAtNormalLevel) {
  const auto normal = makeNoise(kBlock * 60, 21, 0.9f);
  const auto off = outputWith(kParametric, false, normal);
  const float peak = peakOf(off);
  EXPECT_GT(peak, 0.0f);
  // Two rigs with both off differ this much too, by when their load finished.
  EXPECT_LT(settledMaxChannelDiff(outputWith(kParametric, true, normal), off, 0), peak * 1e-5f);
  EXPECT_FALSE(blockMuted());
}

TEST_F(ParametricGuardChainTest, CapReachesTheModel) {
  const auto loud = makeNoise(kBlock * 60, 22, 6.0f);
  EXPECT_NE(outputWith(kParametric, true, loud), outputWith(kParametric, false, loud));
}

// What the block's warning is drawn from.
TEST_F(ParametricGuardChainTest, InputOverTheCeilingIsReportedOnce) {
  const auto levels = [this] { return proc->getMeterLevels()["blocks"]["amp"]; };
  load(kParametric);
  set(true, true);
  play(std::vector<float>(kBlock * 60, 0.0f));  // past the load's fade-in
  levels();

  play(makeSine(kBlock * 60, 1000.0, 0.5f));
  EXPECT_FALSE(levels().hasProperty("inputOver"));

  play(makeSine(kBlock * 60, 1000.0, 2.0f));
  const juce::var hot = levels();
  EXPECT_NEAR(static_cast<double>(hot["inputOver"]), 6.02, 0.3);
  EXPECT_TRUE(static_cast<bool>(hot["inputCapped"]));
  EXPECT_FALSE(levels().hasProperty("inputOver"));  // taken by the last poll

  set(false, true);
  play(makeSine(kBlock * 60, 1000.0, 2.0f));
  const juce::var uncapped = levels();
  EXPECT_NEAR(static_cast<double>(uncapped["inputOver"]), 6.02, 0.3);
  EXPECT_FALSE(static_cast<bool>(uncapped["inputCapped"]));
}

TEST_F(ParametricGuardChainTest, SnapshotCapturesNeverWarn) {
  load("a2-amp-test.nam");
  set(true, true);
  play(makeSine(kBlock * 60, 1000.0, 4.0f));
  EXPECT_FALSE(proc->getMeterLevels()["blocks"]["amp"].hasProperty("inputOver"));
}

TEST_F(ParametricGuardChainTest, BurstingModelIsMutedAndReported) {
  const auto in = makeNoise(kBlock * 60, 23, 0.5f);
  const auto hot = [](nlohmann::json& m) { m["weights"].back() = 5000.0; };  // the head scale
  load(kParametric, hot);
  set(true, false);
  EXPECT_GT(peakOf(play(in)), 10.0f);
  EXPECT_FALSE(blockMuted());

  load(kParametric, hot);
  set(true, true);
  const auto out = play(in);
  EXPECT_LE(peakOf(out), ParametricOutputGuard::kLimit * 1.01f);
  EXPECT_LT(peakOf(out, kBlock * 30), 1e-5f);  // the faceplate EQ rings on below -100 dB
  EXPECT_TRUE(blockMuted());
}

TEST_F(ParametricGuardChainTest, OutputThatIsNotFiniteNeverLeavesTheBlock) {
  load(kParametric, [](nlohmann::json& m) { m["weights"].back() = 3.0e38; });
  set(true, false);
  proc->setBlockParam("amp", "outputGain", 1.0);  // +24 dB: past the largest float
  EXPECT_TRUE(allFinite(play(makeNoise(kBlock * 60, 24, 0.9f))));
}

TEST_F(ParametricGuardChainTest, NeitherAddsLatency) {
  load(kParametric);
  set(false, false);
  const int without = proc->getLatencySamples();
  set(true, true);
  EXPECT_EQ(proc->getLatencySamples(), without);
}

bool capOn(TONE3000Processor& p) { return p.parameters.getRawParameterValue("parametricInputCap")->load() > 0.5f; }

TEST(ParametricGuardSettingsTest, CapIsSavedWithTheProjectAndOnByDefault) {
  juce::MemoryBlock state;
  {
    TONE3000Processor a;
    EXPECT_TRUE(capOn(a));
    a.parameters.getParameter("parametricInputCap")->setValueNotifyingHost(0.0f);
    a.getStateInformation(state);
  }
  TONE3000Processor b;
  b.setStateInformation(state.getData(), static_cast<int>(state.getSize()));
  EXPECT_FALSE(capOn(b));
}

// A project from before the setting existed: on, even where this machine's
// default for new instances is off.
TEST(ParametricGuardSettingsTest, OlderProjectsOpenWithTheCapOn) {
  juce::MemoryBlock saved;
  TONE3000Processor a;
  a.getStateInformation(saved);
  auto tree = juce::ValueTree::readFromData(static_cast<const char*>(saved.getData()) + 4, saved.getSize() - 4);
  auto params = tree.getChildWithName("PARAMETERS");
  ASSERT_TRUE(params.isValid());
  const auto cap = params.getChildWithProperty("id", "parametricInputCap");
  ASSERT_TRUE(cap.isValid());
  params.removeChild(cap, nullptr);
  juce::MemoryBlock old;
  {
    juce::MemoryOutputStream out(old, false);
    out.write("T3KB", 4);
    tree.writeToStream(out);
  }

  TONE3000Processor b;
  b.parameters.getParameter("parametricInputCap")->setValueNotifyingHost(0.0f);
  b.setStateInformation(old.getData(), static_cast<int>(old.getSize()));
  EXPECT_TRUE(capOn(b));
}

// The guard belongs to the computer: a project saved with it off must not
// switch it off here.
TEST(ParametricGuardSettingsTest, ProjectsCannotSwitchTheGuardOff) {
  juce::MemoryBlock state;
  {
    TONE3000Processor a;
    a.setOutputGuardEnabled(false, /*persist=*/false);
    a.getStateInformation(state);
  }
  TONE3000Processor b;
  b.setOutputGuardEnabled(true, /*persist=*/false);
  b.setStateInformation(state.getData(), static_cast<int>(state.getSize()));
  EXPECT_TRUE(b.getOutputGuardEnabled());
  EXPECT_TRUE(static_cast<bool>(b.getChainState(-1)["outputGuard"]));
}

}  // namespace
