// Local file loading (loadLocalTonePath for the UI's drops and file pickers,
// loadLocalToneUrls for the iOS document picker, loadLocalTone as the
// byte-array form of the same pipeline): load-time validation (NAM files
// must be A2), and that accepted files ride the normal load pipeline as
// `local` blocks: background load from the content-addressed stash (no
// network), IR mix defaults by kernel length, folder loads as one
// multi-model tone whose full model list survives switches.
//
// The entry points write their stash into the real app-data
// LocalModels folder. The names are content hashes, so repeated runs reuse
// the same few small files (and the week-based GC clears them eventually).

#include "chain_test_helpers.h"
#include "NAM/get_dsp.h"
#include "json.hpp"

#include <gtest/gtest.h>

#include <cstring>
#include <functional>

#if !JUCE_WINDOWS
#include <sys/stat.h>  // chmod, for the unwritable-directory heal test
#include <unistd.h>    // geteuid: root ignores permission bits, so that leg skips
#endif

namespace {

// fileEntry / testFileEntry / filesOf (the { name, data } entries
// loadLocalTone takes) live in chain_test_helpers.h.

// First tone block of the (mono) chain, or void when none.
juce::var firstToneBlock(TONE3000Processor& proc) {
  const juce::var state = proc.getChainState(-1);
  if (const auto* lane = state["chain"].getArray())
    for (const auto& item : *lane)
      if (item["kind"].toString() == "tone")
        return item;
  return {};
}

}  // namespace

TEST(LocalLoadTest, A2NamFileLoadsAsLocalBlock) {
  TONE3000Processor proc;
  const juce::var res =
      proc.loadLocalTone("a2-amp-test", filesOf({testFileEntry("a2-amp-test.nam")}));
  EXPECT_TRUE(res["error"].isVoid()) << res["error"].toString().toStdString();
  ASSERT_TRUE(res["blockId"].toString().isNotEmpty());
  ASSERT_TRUE(waitForChainLoaded(proc));

  const juce::var block = firstToneBlock(proc);
  EXPECT_EQ(block["blockId"].toString(), res["blockId"].toString());
  EXPECT_TRUE(static_cast<bool>(block["tone"]["local"]));
  EXPECT_EQ(block["tone"]["format"].toString(), juce::String("nam"));
  EXPECT_EQ(block["tone"]["title"].toString(), juce::String("a2-amp-test"));
  // Model names drop the extension too.
  ASSERT_EQ(block["tone"]["models"].size(), 1);
  EXPECT_EQ(block["tone"]["models"][0]["name"].toString(), juce::String("a2-amp-test"));
}

TEST(LocalLoadTest, FolderLoadsAsOneTonePerFileModelsSurviveSwitch) {
  TONE3000Processor proc;
  const juce::var res = proc.loadLocalTone(
      "My Pack", filesOf({testFileEntry("a2-amp-test.nam"), testFileEntry("a2-amp-cab-test.nam")}));
  EXPECT_TRUE(res["error"].isVoid()) << res["error"].toString().toStdString();
  ASSERT_TRUE(waitForChainLoaded(proc));

  juce::var block = firstToneBlock(proc);
  EXPECT_EQ(block["tone"]["title"].toString(), juce::String("My Pack"));
  ASSERT_EQ(block["tone"]["models"].size(), 2);
  // Local summary models carry their stash URL: it's what the picker's
  // switch call sends back down.
  const juce::var second = block["tone"]["models"][1];
  ASSERT_TRUE(second["model_url"].toString().startsWith("file://"));

  ASSERT_TRUE(proc.switchModel(block["blockId"].toString().toStdString(),
                               static_cast<int>(second["id"]), second));
  ASSERT_TRUE(waitForChainLoaded(proc));

  // The switch keeps the whole local model list (catalog tones would prune
  // to the picked model here).
  block = firstToneBlock(proc);
  EXPECT_EQ(static_cast<int>(block["activeModelId"]), static_cast<int>(second["id"]));
  EXPECT_EQ(block["tone"]["models"].size(), 2);
}

TEST(LocalLoadTest, DropOnExistingToneBlockSwapsInPlace) {
  TONE3000Processor proc;
  const juce::var first =
      proc.loadLocalTone("a2-amp-test", filesOf({testFileEntry("a2-amp-test.nam")}));
  ASSERT_TRUE(first["blockId"].toString().isNotEmpty());
  ASSERT_TRUE(waitForChainLoaded(proc));
  const juce::String blockId = first["blockId"].toString();

  const juce::var swapped = proc.loadLocalTone(
      "cab-ir-test", filesOf({testFileEntry("cab-ir-test.wav")}), blockId.toStdString());
  EXPECT_TRUE(swapped["error"].isVoid()) << swapped["error"].toString().toStdString();
  EXPECT_EQ(swapped["blockId"].toString(), blockId);
  ASSERT_TRUE(waitForChainLoaded(proc));

  const juce::var block = firstToneBlock(proc);
  EXPECT_EQ(block["blockId"].toString(), blockId);
  EXPECT_EQ(block["tone"]["title"].toString(), juce::String("cab-ir-test"));
  EXPECT_EQ(block["tone"]["format"].toString(), juce::String("ir"));

  // Still a single tone block (didn't insert a second).
  const juce::var state = proc.getChainState(-1);
  int tones = 0;
  if (const auto* lane = state["chain"].getArray())
    for (const auto& item : *lane)
      if (item["kind"].toString() == "tone")
        ++tones;
  EXPECT_EQ(tones, 1);
}

TEST(LocalLoadTest, IrMixDefaultsFollowKernelLength) {
  // Short (cab) IR: fully wet by default.
  {
    TONE3000Processor proc;
    proc.loadLocalTone("cab-ir-test", filesOf({testFileEntry("cab-ir-test.wav")}));
    ASSERT_TRUE(waitForChainLoaded(proc));
    const juce::var block = firstToneBlock(proc);
    EXPECT_FALSE(static_cast<bool>(block["irLong"]));
    EXPECT_FLOAT_EQ(static_cast<float>(block["params"]["mix"]), 1.0f);
  }
  // Long (reverb) IR: half wet by default, same as a Select-flow load.
  {
    TONE3000Processor proc;
    proc.loadLocalTone("reverb-ir-mono-test", filesOf({testFileEntry("reverb-ir-mono-test.wav")}));
    ASSERT_TRUE(waitForChainLoaded(proc));
    const juce::var block = firstToneBlock(proc);
    EXPECT_TRUE(static_cast<bool>(block["irLong"]));
    EXPECT_FLOAT_EQ(static_cast<float>(block["params"]["mix"]), 0.5f);
  }
}

// Parametric (knob-conditioned) NAM: the drop-time gate admits the
// architecture, the loaded engine surfaces its knob specs on the block, and
// setBlockNamParam moves a knob and is reflected back in the chain state.
// Snapshot models must keep surfacing no specs at all, which is what the UI
// keys off to decide whether to draw a knob row.
TEST(LocalLoadTest, ParametricNamExposesKnobsAndAcceptsEdits) {
  TONE3000Processor proc;
  const juce::var res = proc.loadLocalTone(
      "parametric-concat-test", filesOf({testFileEntry("parametric-concat-test.nam")}));
  EXPECT_TRUE(res["error"].isVoid()) << res["error"].toString().toStdString();
  const juce::String blockId = res["blockId"].toString();
  ASSERT_TRUE(blockId.isNotEmpty());
  ASSERT_TRUE(waitForChainLoaded(proc));

  const juce::var block = firstToneBlock(proc);
  const juce::var specsVar = block["namParamSpecs"];
  const auto* specs = specsVar.getArray();
  ASSERT_NE(specs, nullptr) << "parametric model surfaced no knob specs";
  ASSERT_EQ(specs->size(), 2);

  // Spec 0: a continuous gain over its faceplate range, not a normalized 0..1.
  EXPECT_EQ((*specs)[0]["name"].toString(), juce::String("gain"));
  EXPECT_EQ((*specs)[0]["type"].toString(), juce::String("continuous"));
  EXPECT_DOUBLE_EQ(static_cast<double>((*specs)[0]["min"]), 0.0);
  EXPECT_DOUBLE_EQ(static_cast<double>((*specs)[0]["max"]), 10.0);

  // Spec 1: a switch, carrying the option names the UI labels itself with.
  EXPECT_EQ((*specs)[1]["name"].toString(), juce::String("mode"));
  EXPECT_EQ((*specs)[1]["type"].toString(), juce::String("switch"));
  const juce::var enumNamesVar = (*specs)[1]["enumNames"];
  const auto* enumNames = enumNamesVar.getArray();
  ASSERT_NE(enumNames, nullptr);
  ASSERT_EQ(enumNames->size(), 3);
  EXPECT_EQ((*enumNames)[0].toString(), juce::String("clean"));
  EXPECT_EQ((*enumNames)[2].toString(), juce::String("lead"));

  // Knob values, read through a helper: getArray() hands back a pointer into
  // the var it is called on, so the chain of temporaries in
  // firstToneBlock(proc)["params"]["namParamValues"] would dangle. Each var is
  // held in a named local instead.
  const auto knobValues = [](TONE3000Processor& p) {
    const juce::var block = firstToneBlock(p);
    const juce::var params = block["params"];
    const juce::var values = params["namParamValues"];
    std::vector<double> out;
    if (const auto* array = values.getArray())
      for (const auto& v : *array)
        out.push_back(static_cast<double>(v));
    return out;
  };

  // Values start at the model's own defaults.
  const std::vector<double> initial = knobValues(proc);
  ASSERT_EQ(initial.size(), 2u);
  EXPECT_DOUBLE_EQ(initial[0], 5.0);

  // A knob edit lands and reads back.
  EXPECT_TRUE(proc.setBlockNamParam(blockId.toStdString(), 0, 8.25));
  const std::vector<double> moved = knobValues(proc);
  ASSERT_EQ(moved.size(), 2u);
  EXPECT_NEAR(moved[0], 8.25, 1e-4);

  // Out-of-range values clamp to the spec rather than being rejected, and a
  // switch rounds to a whole index (native throws on a fractional one).
  EXPECT_TRUE(proc.setBlockNamParam(blockId.toStdString(), 0, 99.0));
  EXPECT_TRUE(proc.setBlockNamParam(blockId.toStdString(), 1, 1.6));
  const std::vector<double> clamped = knobValues(proc);
  ASSERT_EQ(clamped.size(), 2u);
  EXPECT_DOUBLE_EQ(clamped[0], 10.0);
  EXPECT_DOUBLE_EQ(clamped[1], 2.0);

  // An index past the end is refused, not clamped: it would silently move
  // the wrong knob.
  EXPECT_FALSE(proc.setBlockNamParam(blockId.toStdString(), 7, 1.0));
}

// A2's layout at a width the fast engine wasn't compiled for (it only exists
// at 3 and 8 channels). The gate admits it and it runs on the generic engine.
// The loosening is width only: a network that breaks any other A2 rule is
// still refused at drop time.
TEST(LocalLoadTest, WideA2ShapedNamLoadsOnTheGenericEngine) {
  {
    TONE3000Processor proc;
    const juce::var res =
        proc.loadLocalTone("a2-wide-16ch-test", filesOf({testFileEntry("a2-wide-16ch-test.nam")}));
    EXPECT_TRUE(res["error"].isVoid()) << res["error"].toString().toStdString();
    ASSERT_TRUE(waitForChainLoaded(proc));
    const juce::var block = firstToneBlock(proc);
    EXPECT_TRUE(static_cast<bool>(block["loaded"]));
    EXPECT_FALSE(static_cast<bool>(block["loadFailed"]));
  }

  // Same file with one dilation changed: no longer A2-shaped at any width.
  juce::var broken = juce::JSON::parse(testFile("a2-wide-16ch-test.nam"));
  auto* layer = broken["config"]["layers"][0].getDynamicObject();
  ASSERT_NE(layer, nullptr);
  juce::Array<juce::var> dilations = *layer->getProperty("dilations").getArray();
  dilations.set(0, static_cast<int>(dilations[0]) + 1);
  layer->setProperty("dilations", dilations);
  const juce::String brokenJson = juce::JSON::toString(broken);

  TONE3000Processor proc;
  const juce::var res = proc.loadLocalTone(
      "not-a2", filesOf({fileEntry("not-a2.nam", juce::Base64::toBase64(
                                                     brokenJson.toRawUTF8(),
                                                     brokenJson.getNumBytesAsUTF8()))}));
  EXPECT_EQ(res["error"].toString(),
            juce::String("Only A2 and parametric NAM files are supported"));
}

TEST(LocalLoadTest, SnapshotNamExposesNoKnobs) {
  TONE3000Processor proc;
  const juce::var res =
      proc.loadLocalTone("a2-amp-test", filesOf({testFileEntry("a2-amp-test.nam")}));
  EXPECT_TRUE(res["error"].isVoid()) << res["error"].toString().toStdString();
  ASSERT_TRUE(waitForChainLoaded(proc));

  const juce::var block = firstToneBlock(proc);
  EXPECT_TRUE(block["namParamSpecs"].isVoid());
  EXPECT_TRUE(block["params"]["namParamValues"].isVoid());
  EXPECT_FALSE(proc.setBlockNamParam(res["blockId"].toString().toStdString(), 0, 1.0));
}

// The tile's glyph: a local tone carries the catalog `gear` id when the
// processor can infer one from the file, and no `gear` at all otherwise (the
// UI then keeps its generic file icon). Folders take the first file's answer.
TEST(LocalLoadTest, GearIsInferredFromNamMetadataAndIrLength) {
  const auto gearOf = [](const juce::String& title, const juce::Array<juce::var>& files) {
    TONE3000Processor proc;
    const juce::var res = proc.loadLocalTone(title, filesOf(files));
    EXPECT_TRUE(res["error"].isVoid()) << res["error"].toString().toStdString();
    EXPECT_TRUE(waitForChainLoaded(proc));
    return firstToneBlock(proc)["tone"]["gear"];
  };

  // metadata.gear_type spellings map onto the catalog ids.
  EXPECT_EQ(gearOf("amp", {testFileEntry("a2-am-test-2.nam")}).toString(), juce::String("amp"));
  EXPECT_EQ(gearOf("amp cab", {testFileEntry("a2-amp-cab-test.nam")}).toString(),
            juce::String("amp-cab"));
  // No metadata: no gear (not an amp by default).
  EXPECT_TRUE(gearOf("plain", {testFileEntry("a2-amp-test.nam")}).isVoid());

  // Unknown free text stays unknown: the real A2 file with a made-up type.
  juce::var odd = juce::JSON::parse(testFile("a2-amp-test.nam"));
  juce::DynamicObject::Ptr metadata = new juce::DynamicObject();
  metadata->setProperty("gear_type", "synth");
  odd.getDynamicObject()->setProperty("metadata", juce::var(metadata.get()));
  const juce::String oddJson = juce::JSON::toString(odd);
  EXPECT_TRUE(gearOf("odd", {fileEntry("odd.nam", juce::Base64::toBase64(
                                                       oddJson.toRawUTF8(),
                                                       oddJson.getNumBytesAsUTF8()))})
                  .isVoid());

  // IRs: cab-length kernels are cabs, reverbs stay generic.
  EXPECT_EQ(gearOf("cab", {testFileEntry("cab-ir-test.wav")}).toString(), juce::String("cab"));
  EXPECT_TRUE(gearOf("verb", {testFileEntry("reverb-ir-mono-test.wav")}).isVoid());

  // Folder: the first file decides.
  EXPECT_EQ(gearOf("pack", {testFileEntry("a2-amp-cab-test.nam"), testFileEntry("a2-am-test-2.nam")})
                .toString(),
            juce::String("amp-cab"));
}

TEST(LocalLoadTest, RejectsBadFilesAndSkipsThemInFolders) {
  TONE3000Processor proc;

  // Valid JSON, wrong architecture: rejected at drop time (never reaches
  // the background loader, whose failure UI would suggest retrying).
  const juce::String lstm = R"({"version":"0.5.4","architecture":"LSTM","config":{}})";
  const juce::String lstm64 = juce::Base64::toBase64(lstm.toRawUTF8(), lstm.getNumBytesAsUTF8());
  juce::var res = proc.loadLocalTone("model", filesOf({fileEntry("model.nam", lstm64)}));
  EXPECT_EQ(res["error"].toString(),
            juce::String("Only A2 and parametric NAM files are supported"));

  res = proc.loadLocalTone("bad", filesOf({fileEntry("bad.wav", juce::Base64::toBase64("x", 1))}));
  EXPECT_EQ(res["error"].toString(), juce::String("Not a valid WAV file"));

  res = proc.loadLocalTone("notes",
                           filesOf({fileEntry("notes.txt", juce::Base64::toBase64("hi", 2))}));
  EXPECT_EQ(res["error"].toString(), juce::String("Only .nam, .pnam and .wav files are supported"));

  // A rejected drop must not leave a block behind.
  EXPECT_TRUE(firstToneBlock(proc).isVoid());

  // A folder with one bad file still loads the good ones.
  res = proc.loadLocalTone(
      "Mixed Pack", filesOf({fileEntry("model.nam", lstm64), testFileEntry("a2-amp-test.nam")}));
  EXPECT_TRUE(res["error"].isVoid()) << res["error"].toString().toStdString();
  ASSERT_TRUE(waitForChainLoaded(proc));
  EXPECT_EQ(firstToneBlock(proc)["tone"]["models"].size(), 1);
}

// loadLocalTonePath: the UI's drops and the tile menus' Load File / Load
// Folder pickers. Same pipeline as loadLocalTone but fed from disk paths; a
// directory loads by the folder rules (majority extension, natural order,
// title from the folder name).

TEST(LocalLoadTest, PathLoadsSingleFileAndSwapsInPlace) {
  TONE3000Processor proc;
  const juce::var res = proc.loadLocalTonePath(testFile("a2-amp-test.nam"));
  EXPECT_TRUE(res["error"].isVoid()) << res["error"].toString().toStdString();
  ASSERT_TRUE(res["blockId"].toString().isNotEmpty());
  ASSERT_TRUE(waitForChainLoaded(proc));

  juce::var block = firstToneBlock(proc);
  EXPECT_TRUE(static_cast<bool>(block["tone"]["local"]));
  EXPECT_EQ(block["tone"]["format"].toString(), juce::String("nam"));
  EXPECT_EQ(block["tone"]["title"].toString(), juce::String("a2-amp-test"));

  // Targeting an existing tone block replaces in place, like a drop on a tile.
  const juce::String blockId = res["blockId"].toString();
  const juce::var swapped =
      proc.loadLocalTonePath(testFile("cab-ir-test.wav"), blockId.toStdString());
  EXPECT_EQ(swapped["blockId"].toString(), blockId);
  ASSERT_TRUE(waitForChainLoaded(proc));
  block = firstToneBlock(proc);
  EXPECT_EQ(block["blockId"].toString(), blockId);
  EXPECT_EQ(block["tone"]["format"].toString(), juce::String("ir"));
  EXPECT_EQ(block["tone"]["title"].toString(), juce::String("cab-ir-test"));
}

namespace {

// A solid-colour cover image file, in the format its extension names.
void writeCover(const juce::File& file, int width, int height, juce::Colour colour) {
  juce::Image cover(juce::Image::RGB, width, height, true);
  cover.clear(cover.getBounds(), colour);
  juce::FileOutputStream out(file);
  auto* format = juce::ImageFileFormat::findImageFormatForFileExtension(file);
  ASSERT_TRUE(out.openedOk() && format != nullptr && format->writeImageToStream(cover, out));
}

// The stash copy a tone summary's `local_image` names.
juce::File artworkOf(const juce::var& tone) {
  return juce::URL(tone["local_image"].toString()).getLocalFile();
}

}  // namespace

TEST(LocalLoadTest, FolderArtworkIsStashedAsSmallJpegAndReopensFromPreset) {
  juce::TemporaryFile temp;
  const auto folder = temp.getFile().getChildFile("My Pack");
  const auto presets = temp.getFile().getChildFile("Presets");
  for (const auto* model : {"a2-amp-test.nam", "cab-ir-test.wav"}) {
    SCOPED_TRACE(model);
    ASSERT_TRUE(folder.createDirectory());
    ASSERT_TRUE(testFile(model).copyFileTo(folder.getChildFile(model)));
    // `folder` outranks `cover`, and names match whatever their case.
    writeCover(folder.getChildFile("cover.jpg"), 64, 64, juce::Colours::blue);
    writeCover(folder.getChildFile("Folder.PNG"), 1200, 900, juce::Colours::orange);

    juce::String presetId;
    juce::File stash;
    {
      TONE3000Processor proc;
      proc.setPresetStoreForTesting(presets);
      ASSERT_TRUE(proc.loadLocalTonePath(folder)["error"].isVoid());
      ASSERT_TRUE(waitForChainLoaded(proc));
      const auto tone = firstToneBlock(proc)["tone"];
      EXPECT_EQ(tone["images"].size(), 0);
      stash = artworkOf(tone);
      ASSERT_TRUE(stash.existsAsFile());
      EXPECT_EQ(stash.getFileExtension(), juce::String(".jpg"));
      const auto image = juce::ImageFileFormat::loadFrom(stash);
      ASSERT_EQ(image.getBounds(), juce::Rectangle<int>(512, 512));
      const auto centre = image.getPixelAt(256, 256);
      EXPECT_GT(centre.getRed(), 200);
      EXPECT_LT(centre.getBlue(), 60);
      presetId = proc.savePreset("Folder cover")["id"].toString();
      ASSERT_TRUE(presetId.isNotEmpty());
    }

    // Neither the source folder nor the stash copy is needed to reopen it.
    ASSERT_TRUE(folder.deleteRecursively());
    ASSERT_TRUE(stash.deleteFile());
    TONE3000Processor reopened;
    reopened.setPresetStoreForTesting(presets);
    ASSERT_TRUE(reopened.loadPreset(presetId));
    ASSERT_TRUE(waitForChainLoaded(reopened));
    EXPECT_EQ(artworkOf(firstToneBlock(reopened)["tone"]), stash);
    EXPECT_TRUE(stash.existsAsFile());
  }
}

TEST(LocalLoadTest, OnlyArtworkAnImportWritesIsAccepted) {
  const auto accepted = [](int side, const char* name) {
    juce::TemporaryFile temp(name);
    writeCover(temp.getFile(), side, side, juce::Colours::orange);
    juce::MemoryBlock bytes;
    EXPECT_TRUE(temp.getFile().loadFileAsData(bytes));
    return TONE3000Processor::isLocalArtwork(bytes.getData(), bytes.getSize());
  };
  EXPECT_TRUE(accepted(512, "cover.jpg"));
  EXPECT_FALSE(accepted(513, "cover.jpg"));
  EXPECT_FALSE(accepted(512, "cover.png"));
  EXPECT_FALSE(TONE3000Processor::isLocalArtwork(nullptr, 0));

  // A stored URL only ever names a file inside the stash.
  const juce::String outside = juce::URL(testFile("cab-ir-test.wav")).toString(false);
  EXPECT_EQ(TONE3000Processor::localArtworkFile(outside), juce::File());
}

TEST(LocalLoadTest, MissingNestedOrBrokenFolderArtworkLeavesTheModelAvailableForMatching) {
  juce::TemporaryFile temp;
  const auto folder = temp.getFile();
  const auto nested = folder.getChildFile("cab");
  ASSERT_TRUE(nested.createDirectory());
  const auto ir = nested.getChildFile("cab.wav");
  ASSERT_TRUE(testFile("cab-ir-test.wav").copyFileTo(ir));
  writeCover(nested.getChildFile("folder.png"), 2, 2, juce::Colours::orange);
  TONE3000Processor proc;
  std::string blockId;
  const auto expectFallback = [&](const juce::File& source) {
    const auto loaded = proc.loadLocalTonePath(source, blockId);
    ASSERT_TRUE(loaded["error"].isVoid());
    blockId = loaded["blockId"].toString().toStdString();
    ASSERT_TRUE(waitForChainLoaded(proc));
    const auto tone = firstToneBlock(proc)["tone"];
    EXPECT_EQ(tone["gear"].toString(), juce::String("cab"));
    EXPECT_TRUE(tone["local_image"].isVoid());
    EXPECT_TRUE(tone["models"][0]["content_hash"].toString().startsWith("ir-content-v1:"));
  };
  expectFallback(folder);
  juce::MemoryBlock png;
  ASSERT_TRUE(nested.getChildFile("folder.png").loadFileAsData(png));
  ASSERT_GT(png.getSize(), 24u);
  ASSERT_TRUE(folder.getChildFile("folder.png").replaceWithData(png.getData(), 24));
  expectFallback(folder);
  expectFallback(ir);  // Load File ignores the image beside the IR.
}

TEST(LocalLoadTest, PathLoadsFolderMajorityExtensionInNaturalOrder) {
  // Scratch folder: three distinct .nam files whose natural order differs
  // from lexicographic ("amp 10" sorts before "amp 2" there), one of them in
  // a subfolder (recursion), plus a minority .wav and a stray .txt (ignored).
  const juce::File dir =
      juce::File::getSpecialLocation(juce::File::tempDirectory).getChildFile("t3k-pack-test");
  dir.deleteRecursively();
  ASSERT_TRUE(dir.getChildFile("More").createDirectory());
  ASSERT_TRUE(testFile("a2-amp-test.nam").copyFileTo(dir.getChildFile("amp 2.nam")));
  ASSERT_TRUE(testFile("a2-amp-cab-test.nam").copyFileTo(dir.getChildFile("amp 10.nam")));
  ASSERT_TRUE(
      testFile("a2-am-test-2.nam").copyFileTo(dir.getChildFile("More").getChildFile("amp 1.nam")));
  ASSERT_TRUE(testFile("cab-ir-test.wav").copyFileTo(dir.getChildFile("cab.wav")));
  ASSERT_TRUE(dir.getChildFile("notes.txt").replaceWithText("hi"));

  TONE3000Processor proc;
  const juce::var res = proc.loadLocalTonePath(dir);
  EXPECT_TRUE(res["error"].isVoid()) << res["error"].toString().toStdString();
  ASSERT_TRUE(waitForChainLoaded(proc));

  const juce::var block = firstToneBlock(proc);
  EXPECT_EQ(block["tone"]["title"].toString(), juce::String("t3k-pack-test"));
  EXPECT_EQ(block["tone"]["format"].toString(), juce::String("nam"));
  ASSERT_EQ(block["tone"]["models"].size(), 3)
      << "models: " << juce::JSON::toString(block["tone"]["models"]).toStdString();
  EXPECT_EQ(block["tone"]["models"][0]["name"].toString(), juce::String("amp 1"));
  EXPECT_EQ(block["tone"]["models"][1]["name"].toString(), juce::String("amp 2"));
  EXPECT_EQ(block["tone"]["models"][2]["name"].toString(), juce::String("amp 10"));

  dir.deleteRecursively();
}

TEST(LocalLoadTest, PathRejectsBadInputs) {
  TONE3000Processor proc;

  juce::var res = proc.loadLocalTonePath(juce::File("/nonexistent-t3k/missing.nam"));
  EXPECT_EQ(res["error"].toString(), juce::String("Couldn't read the file"));

  const juce::File dir = juce::File::getSpecialLocation(juce::File::tempDirectory)
                             .getChildFile("t3k-pack-reject-test");
  dir.deleteRecursively();
  ASSERT_TRUE(dir.createDirectory().wasOk());
  ASSERT_TRUE(dir.getChildFile("notes.txt").replaceWithText("hi"));

  res = proc.loadLocalTonePath(dir.getChildFile("notes.txt"));
  EXPECT_EQ(res["error"].toString(), juce::String("Only .nam, .pnam and .wav files are supported"));

  // A folder whose only contents are unsupported types has nothing to load.
  res = proc.loadLocalTonePath(dir);
  EXPECT_EQ(res["error"].toString(), juce::String("No .nam, .pnam or .wav files in the folder"));

  // Rejected loads must not leave a block behind.
  EXPECT_TRUE(firstToneBlock(proc).isVoid());
  dir.deleteRecursively();
}

// The stash path a block persists as its model_url is absolute, and the tone
// JSON carrying it lives in presets, DAW/app state and undo snapshots. On iOS
// the app data container's UUID rotates on every reinstall or app update, so
// those paths name a container that is gone. Resolution therefore re-roots the
// (content-hashed) file name under the current stash folder.
TEST(LocalLoadTest, StashUrlResolvesUnderTheCurrentRoot) {
  const juce::File tmp = juce::File::getSpecialLocation(juce::File::tempDirectory);
  const juce::File root = tmp.getChildFile("t3k-stash-" + juce::Uuid().toString());
  const juce::File live = root.getChildFile("deadbeef-4096.nam");
  ASSERT_TRUE(root.createDirectory());
  ASSERT_TRUE(live.replaceWithText("model bytes"));

  // What a preset saved under a previous container holds.
  const juce::String staleUrl =
      juce::URL(tmp.getChildFile("Containers")
                    .getChildFile(juce::Uuid().toString())
                    .getChildFile("LocalModels")
                    .getChildFile("deadbeef-4096.nam"))
          .toString(false);
  EXPECT_EQ(TONE3000Processor::resolveLocalModelFile(root, staleUrl), live);

  // A path that still resolves comes back untouched: every desktop case.
  EXPECT_EQ(TONE3000Processor::resolveLocalModelFile(root, juce::URL(live).toString(false)), live);

  // Nothing to re-root for a catalog URL.
  EXPECT_EQ(TONE3000Processor::resolveLocalModelFile(root, "https://test.invalid/model.nam"),
            juce::File());

  // Bytes that are gone everywhere still read as missing (the caller reports
  // the failure), not as some other file.
  EXPECT_FALSE(
      TONE3000Processor::resolveLocalModelFile(root, staleUrl.replace("deadbeef", "0badc0de"))
          .existsAsFile());

  root.deleteRecursively();
}

// The iOS document picker hands back URLs, whose last path component is
// percent-escaped. Names must come back exactly as the desktop path derives
// them from juce::File, or a file called "Deluxe Reverb 2.nam" loads (and
// stashes, and titles its tile) as "Deluxe%20Reverb%202".
TEST(LocalLoadTest, UrlFileNameIsPercentDecoded) {
  const juce::File dir =
      juce::File::getSpecialLocation(juce::File::tempDirectory).getChildFile("t3k-name");
  const juce::File spaced = dir.getChildFile("Deluxe Reverb 2.nam");
  EXPECT_EQ(TONE3000Processor::localFileNameFromUrl(juce::URL(spaced)), "Deluxe Reverb 2.nam");

  const juce::File accented = dir.getChildFile("Amplificador Válvulas.wav");
  EXPECT_EQ(TONE3000Processor::localFileNameFromUrl(juce::URL(accented)),
            juce::String::fromUTF8("Amplificador V\xc3\xa1lvulas.wav"));

  // A non-file URL has no local file to ask, so the escapes come off the path.
  EXPECT_EQ(TONE3000Processor::localFileNameFromUrl(
                juce::URL("https://test.invalid/x/Deluxe%20Reverb%202.nam")),
            "Deluxe Reverb 2.nam");
}

// The iOS picker path. Compiled on every platform (the DSP suite does not
// build for iOS), fed file:// URLs here, security-scoped ones on the iPad; the
// bytes come through juce::URL::createInputStream either way. Multi-select is
// the folder route on iOS, so it must sort, filter and aggregate errors the
// way loadLocalTonePath does for a folder.
TEST(LocalLoadTest, UrlsLoadMultiSelectInNaturalOrderSkippingBadFiles) {
  const juce::File dir =
      juce::File::getSpecialLocation(juce::File::tempDirectory).getChildFile("t3k-url-test");
  dir.deleteRecursively();
  ASSERT_TRUE(dir.createDirectory().wasOk());
  ASSERT_TRUE(testFile("a2-amp-test.nam").copyFileTo(dir.getChildFile("amp 2.nam")));
  ASSERT_TRUE(testFile("a2-amp-cab-test.nam").copyFileTo(dir.getChildFile("amp 10.nam")));
  ASSERT_TRUE(testFile("a2-am-test-2.nam").copyFileTo(dir.getChildFile("amp 1.nam")));
  ASSERT_TRUE(dir.getChildFile("notes.txt").replaceWithText("hi"));

  // Picker order is arbitrary; hand them over scrambled, with a wrong type and
  // a file that does not exist mixed in.
  TONE3000Processor proc;
  const juce::var res = proc.loadLocalToneUrls({
      juce::URL(dir.getChildFile("amp 10.nam")),
      juce::URL(dir.getChildFile("notes.txt")),
      juce::URL(dir.getChildFile("amp 2.nam")),
      juce::URL(dir.getChildFile("missing.nam")),
      juce::URL(dir.getChildFile("amp 1.nam")),
  });
  EXPECT_TRUE(res["error"].isVoid()) << res["error"].toString().toStdString();
  ASSERT_TRUE(waitForChainLoaded(proc));

  const juce::var block = firstToneBlock(proc);
  EXPECT_EQ(block["tone"]["title"].toString(), juce::String("5 files"));
  EXPECT_EQ(block["tone"]["format"].toString(), juce::String("nam"));
  ASSERT_EQ(block["tone"]["models"].size(), 3)
      << "models: " << juce::JSON::toString(block["tone"]["models"]).toStdString();
  EXPECT_EQ(block["tone"]["models"][0]["name"].toString(), juce::String("amp 1"));
  EXPECT_EQ(block["tone"]["models"][1]["name"].toString(), juce::String("amp 2"));
  EXPECT_EQ(block["tone"]["models"][2]["name"].toString(), juce::String("amp 10"));

  dir.deleteRecursively();
}

TEST(LocalLoadTest, UrlsSingleFileTitlesFromNameAndRejectBadInputs) {
  TONE3000Processor proc;

  // One file: the title is its name without the extension, as on desktop.
  juce::var res = proc.loadLocalToneUrls({juce::URL(testFile("a2-amp-test.nam"))});
  EXPECT_TRUE(res["error"].isVoid()) << res["error"].toString().toStdString();
  ASSERT_TRUE(waitForChainLoaded(proc));
  EXPECT_EQ(firstToneBlock(proc)["tone"]["title"].toString(), juce::String("a2-amp-test"));

  TONE3000Processor rejecting;
  res = rejecting.loadLocalToneUrls({});
  EXPECT_EQ(res["error"].toString(), juce::String("Nothing to load"));

  res = rejecting.loadLocalToneUrls({juce::URL(juce::File("/nonexistent-t3k/missing.nam"))});
  EXPECT_EQ(res["error"].toString(), juce::String("Couldn't read the file"));

  const juce::File dir =
      juce::File::getSpecialLocation(juce::File::tempDirectory).getChildFile("t3k-url-reject");
  dir.deleteRecursively();
  ASSERT_TRUE(dir.createDirectory().wasOk());
  ASSERT_TRUE(dir.getChildFile("notes.txt").replaceWithText("hi"));
  res = rejecting.loadLocalToneUrls({juce::URL(dir.getChildFile("notes.txt"))});
  EXPECT_EQ(res["error"].toString(), juce::String("Only .nam, .pnam and .wav files are supported"));

  // The folder cap (300 files) applies to a multi-select too. Nothing is read
  // before the cap fires, so the URLs need not exist.
  juce::Array<juce::URL> many;
  for (int i = 0; i < 301; ++i)
    many.add(juce::URL(dir.getChildFile("amp " + juce::String(i) + ".nam")));
  res = rejecting.loadLocalToneUrls(many);
  EXPECT_EQ(res["error"].toString(), juce::String("Too many files (max 300)"));

  EXPECT_TRUE(firstToneBlock(rejecting).isVoid());
  dir.deleteRecursively();
}

// ensureWritableDir heals the app-data wound behind github issue #76: a
// folder left root-owned (sudo'd install script, restored backup) fails
// every stash and settings write while reads keep working. The plugin can't
// chown it back; it renames the broken node aside (the parent belongs to
// the user) and starts fresh, deleting nothing.
TEST(LocalLoadTest, EnsureWritableDirCreatesHealsAndPreservesEvidence) {
  const juce::File tmp = juce::File::getSpecialLocation(juce::File::tempDirectory)
                             .getChildFile("t3k-ensure-" + juce::Uuid().toString());
  ASSERT_TRUE(tmp.createDirectory().wasOk());

  // Missing: created outright.
  const juce::File fresh = tmp.getChildFile("data");
  EXPECT_TRUE(TONE3000Processor::ensureWritableDir(fresh));
  EXPECT_TRUE(fresh.isDirectory());

  // Healthy: untouched, contents kept, nothing moved aside.
  ASSERT_TRUE(fresh.getChildFile("keep.bin").replaceWithText("bytes"));
  EXPECT_TRUE(TONE3000Processor::ensureWritableDir(fresh));
  EXPECT_TRUE(fresh.getChildFile("keep.bin").existsAsFile());
  EXPECT_EQ(tmp.findChildFiles(juce::File::findFilesAndDirectories, false).size(), 1);

  // A file squatting on the path: moved aside with its bytes, a directory
  // takes its place.
  const juce::File squat = tmp.getChildFile("squat");
  ASSERT_TRUE(squat.replaceWithText("old"));
  EXPECT_TRUE(TONE3000Processor::ensureWritableDir(squat));
  EXPECT_TRUE(squat.isDirectory());
  bool asideKeptBytes = false;
  for (const auto& sibling : tmp.findChildFiles(juce::File::findFiles, false))
    if (sibling.getFileName().startsWith("squat") && sibling.loadFileAsString() == "old")
      asideKeptBytes = true;
  EXPECT_TRUE(asideKeptBytes);

#if !JUCE_WINDOWS
  // The restored-backup shape: a directory the user still owns, write bits
  // stripped. Healed in place by putting the mode back, so its contents
  // never move. The root-owned variant takes the rename-aside path instead;
  // a test can't stage that unprivileged, and root sails past permission
  // bits anyway, so this leg is unprivileged-only.
  if (geteuid() != 0) {
    const juce::File locked = tmp.getChildFile("locked");
    ASSERT_TRUE(locked.createDirectory().wasOk());
    ASSERT_TRUE(locked.getChildFile("old.t3kpreset").replaceWithText("preset"));
    ASSERT_EQ(::chmod(locked.getFullPathName().toRawUTF8(), 0555), 0);
    ASSERT_FALSE(locked.hasWriteAccess());

    EXPECT_TRUE(TONE3000Processor::ensureWritableDir(locked));
    EXPECT_TRUE(locked.isDirectory());
    EXPECT_TRUE(locked.hasWriteAccess());
    EXPECT_TRUE(locked.getChildFile("old.t3kpreset").existsAsFile());
    // Only the owner got the write bit back: the folder holds the user's
    // sign-in tokens, so 0555 must heal to 0755, never 0777.
    struct stat healed {};
    ASSERT_EQ(::stat(locked.getFullPathName().toRawUTF8(), &healed), 0);
    EXPECT_EQ(healed.st_mode & 0777, 0755u);
    // Nothing moved aside: the fix happened in place.
    for (const auto& sibling : tmp.findChildFiles(juce::File::findDirectories, false))
      EXPECT_TRUE(sibling == locked || !sibling.getFileName().startsWith("locked"));
  }
#endif

  EXPECT_TRUE(tmp.deleteRecursively());
}

// Artwork for local models: the image embedded in the .nam's metadata.image
// (a data URL, as NAMTRIX writes it) or, failing that, a same-named image
// beside a model. Either becomes the same small JPEG in the local-model
// stash as a folder's cover image and is shipped as the tone's local_image;
// a malformed one never stops the model loading.

namespace {

// A URL that names a file in the local-model stash.
bool inStash(const juce::String& url) {
  return url.isNotEmpty() && TONE3000Processor::localArtworkFile(url) != juce::File();
}

// The centre pixel of the artwork a URL names (transparent black when it
// doesn't decode). Artwork is re-encoded, so tests compare colours, not bytes.
juce::Colour centreOf(const juce::String& url) {
  const juce::Image image = juce::ImageFileFormat::loadFrom(juce::URL(url).getLocalFile());
  return image.isValid() ? image.getPixelAt(image.getWidth() / 2, image.getHeight() / 2)
                         : juce::Colour();
}

bool sameColour(juce::Colour a, juce::Colour b) {
  return std::abs(a.getRed() - b.getRed()) < 24 && std::abs(a.getGreen() - b.getGreen()) < 24 &&
         std::abs(a.getBlue() - b.getBlue()) < 24;
}

// A solid square, encoded. Colours are per test: tests run in parallel
// processes and share the stash, so one that deletes its file must own it.
juce::MemoryBlock encodedSquare(juce::Colour colour, bool png, int side = 64) {
  juce::Image image(juce::Image::RGB, side, side, true);
  image.clear(image.getBounds(), colour);
  juce::MemoryOutputStream out;
  if (png)
    juce::PNGImageFormat().writeImageToStream(image, out);
  else
    juce::JPEGImageFormat().writeImageToStream(image, out);
  return out.getMemoryBlock();
}

std::string dataUrlOf(const juce::MemoryBlock& bytes, const char* mime) {
  return std::string("data:") + mime + ";base64," +
         juce::Base64::toBase64(bytes.getData(), bytes.getSize()).toStdString();
}

// a2-amp-test.nam with metadata.image set to `image` (any JSON value).
std::string namWithImage(const nlohmann::json& image) {
  juce::MemoryBlock bytes;
  EXPECT_TRUE(testFile("a2-amp-test.nam").loadFileAsData(bytes));
  const auto* begin = static_cast<const char*>(bytes.getData());
  nlohmann::json config = nlohmann::json::parse(begin, begin + bytes.getSize());
  config["metadata"]["image"] = image;
  return config.dump();
}

juce::var namEntry(const juce::String& name, const std::string& json) {
  return fileEntry(name, juce::Base64::toBase64(json.data(), json.size()));
}

// The tone's shipped artwork URL (what the block card and tile draw), or "".
juce::String artworkOf(TONE3000Processor& proc) {
  return firstToneBlock(proc)["tone"]["local_image"].toString();
}

juce::File freshDir(const juce::String& name) {
  auto dir = juce::File::getSpecialLocation(juce::File::tempDirectory)
                 .getChildFile("namtrix-artwork-test")
                 .getChildFile(name);
  dir.deleteRecursively();
  dir.createDirectory();
  return dir;
}

void writeBytes(const juce::File& file, const std::string& bytes) {
  ASSERT_TRUE(file.replaceWithData(bytes.data(), bytes.size()));
}

void writeBytes(const juce::File& file, const juce::MemoryBlock& bytes) {
  ASSERT_TRUE(file.replaceWithData(bytes.getData(), bytes.getSize()));
}

}  // namespace

TEST(LocalArtworkTest, EmbeddedJpegIsStashedAndShown) {
  const juce::Colour colour(0xffd03020);
  const std::string nam = namWithImage(dataUrlOf(encodedSquare(colour, false), "image/jpeg"));

  juce::String url;
  {
    TONE3000Processor proc;
    const juce::var res = proc.loadLocalTone("embedded", filesOf({namEntry("embedded.nam", nam)}));
    EXPECT_TRUE(res["error"].isVoid()) << res["error"].toString().toStdString();
    ASSERT_TRUE(waitForChainLoaded(proc));

    url = artworkOf(proc);
    ASSERT_TRUE(url.isNotEmpty()) << "embedded image was not picked up";
    EXPECT_TRUE(inStash(url));
    EXPECT_EQ(juce::URL(url).getLocalFile().getFileExtension(), juce::String(".jpg"));
    EXPECT_EQ(firstToneBlock(proc)["tone"]["images"].size(), 0) << "images is catalog artwork only";
    EXPECT_TRUE(sameColour(centreOf(url), colour));
    // Already a small square JPEG: kept byte for byte, not re-encoded (a
    // re-encode would depend on the platform's JPEG decoder).
    juce::MemoryBlock onDisk;
    ASSERT_TRUE(juce::URL(url).getLocalFile().loadFileAsData(onDisk));
    EXPECT_EQ(onDisk, encodedSquare(colour, false));
  }

  // Named by content: a second load of the same image lands on the same file.
  TONE3000Processor proc;
  proc.loadLocalTone("embedded", filesOf({namEntry("embedded.nam", nam)}));
  ASSERT_TRUE(waitForChainLoaded(proc));
  EXPECT_EQ(artworkOf(proc), url);
}

TEST(LocalArtworkTest, EmbeddedPngIsStashedAndShown) {
  const juce::Colour colour(0xff20b040);
  const auto png = encodedSquare(colour, true);
  TONE3000Processor proc;
  proc.loadLocalTone("png", filesOf({namEntry("png.nam", namWithImage(dataUrlOf(png, "image/png")))}));
  ASSERT_TRUE(waitForChainLoaded(proc));

  const juce::File cached = juce::URL(artworkOf(proc)).getLocalFile();
  ASSERT_TRUE(cached.existsAsFile());
  EXPECT_EQ(cached.getFileExtension(), juce::String(".jpg"));  // the stash keeps JPEGs
  const juce::Image image = juce::ImageFileFormat::loadFrom(cached);
  ASSERT_TRUE(image.isValid());
  EXPECT_EQ(image.getWidth(), 64);  // never upscaled
  EXPECT_TRUE(sameColour(centreOf(artworkOf(proc)), colour));
}

TEST(LocalArtworkTest, SameNamedImageBesideTheModelIsUsed) {
  {
    // Single file; uppercase extension on disk for the case-insensitive match.
    const auto dir = freshDir("sidecar");
    ASSERT_TRUE(testFile("a2-amp-test.nam").copyFileTo(dir.getChildFile("plexi.nam")));
    writeBytes(dir.getChildFile("plexi.JPG"), encodedSquare(juce::Colour(0xff3050d0), false));

    TONE3000Processor proc;
    const juce::var res = proc.loadLocalTonePath(dir.getChildFile("plexi.nam"), {});
    EXPECT_TRUE(res["error"].isVoid()) << res["error"].toString().toStdString();
    ASSERT_TRUE(waitForChainLoaded(proc));

    const juce::File cached = juce::URL(artworkOf(proc)).getLocalFile();
    ASSERT_TRUE(cached.existsAsFile()) << "sidecar image was not picked up";
    // Copied, not referenced in place: the model's folder can move.
    EXPECT_TRUE(inStash(artworkOf(proc)));
    EXPECT_TRUE(sameColour(centreOf(artworkOf(proc)), juce::Colour(0xff3050d0)));
    dir.deleteRecursively();
  }

  {
    // Folder: the first model *with* an image lends it, not just the first model.
    const auto dir = freshDir("sidecar-folder");
    ASSERT_TRUE(testFile("a2-amp-test.nam").copyFileTo(dir.getChildFile("amp 1.nam")));
    ASSERT_TRUE(testFile("a2-amp-cab-test.nam").copyFileTo(dir.getChildFile("amp 2.nam")));
    writeBytes(dir.getChildFile("amp 2.png"), encodedSquare(juce::Colour(0xff30a0a0), true));

    TONE3000Processor proc;
    proc.loadLocalTonePath(dir, {});
    ASSERT_TRUE(waitForChainLoaded(proc));
    EXPECT_TRUE(sameColour(centreOf(artworkOf(proc)), juce::Colour(0xff30a0a0)));
    dir.deleteRecursively();
  }

  {
    const auto dir = freshDir("no-sidecar");
    ASSERT_TRUE(testFile("a2-amp-test.nam").copyFileTo(dir.getChildFile("plexi.nam")));
    TONE3000Processor proc;
    proc.loadLocalTonePath(dir.getChildFile("plexi.nam"), {});
    ASSERT_TRUE(waitForChainLoaded(proc));
    EXPECT_TRUE(artworkOf(proc).isEmpty());
    dir.deleteRecursively();
  }
}

TEST(LocalArtworkTest, EmbeddedImageWinsOverSidecarAndFolderCover) {
  const juce::Colour embeddedColour(0xffd03020);
  const auto embedded = encodedSquare(embeddedColour, false);
  const auto sidecar = encodedSquare(juce::Colour(0xff8040c0), true);

  {
    // Same model: both present.
    const auto dir = freshDir("both");
    writeBytes(dir.getChildFile("amp.nam"), namWithImage(dataUrlOf(embedded, "image/jpeg")));
    writeBytes(dir.getChildFile("amp.png"), sidecar);
    TONE3000Processor proc;
    proc.loadLocalTonePath(dir.getChildFile("amp.nam"), {});
    ASSERT_TRUE(waitForChainLoaded(proc));
    EXPECT_TRUE(sameColour(centreOf(artworkOf(proc)), embeddedColour));
    dir.deleteRecursively();
  }

  {
    // Folder: a later model's embedded image beats an earlier model's
    // sidecar and the folder's cover image.
    const auto dir = freshDir("both-folder");
    ASSERT_TRUE(testFile("a2-amp-test.nam").copyFileTo(dir.getChildFile("a.nam")));
    writeBytes(dir.getChildFile("a.png"), sidecar);
    writeBytes(dir.getChildFile("folder.png"), encodedSquare(juce::Colour(0xff20f020), true));
    writeBytes(dir.getChildFile("b.nam"), namWithImage(dataUrlOf(embedded, "image/jpeg")));
    TONE3000Processor proc;
    proc.loadLocalTonePath(dir, {});
    ASSERT_TRUE(waitForChainLoaded(proc));
    EXPECT_TRUE(sameColour(centreOf(artworkOf(proc)), embeddedColour));
    dir.deleteRecursively();
  }
}

TEST(LocalArtworkTest, FolderCoverWinsOverSidecar) {
  const auto dir = freshDir("cover-and-sidecar");
  ASSERT_TRUE(testFile("a2-amp-test.nam").copyFileTo(dir.getChildFile("a.nam")));
  writeBytes(dir.getChildFile("a.png"), encodedSquare(juce::Colour(0xff8040c0), true));
  writeBytes(dir.getChildFile("cover.jpg"), encodedSquare(juce::Colour(0xff20f020), false));
  TONE3000Processor proc;
  proc.loadLocalTonePath(dir, {});
  ASSERT_TRUE(waitForChainLoaded(proc));
  EXPECT_TRUE(sameColour(centreOf(artworkOf(proc)), juce::Colour(0xff20f020)));
  dir.deleteRecursively();
}

TEST(LocalArtworkTest, MalformedArtworkStillLoadsTheModel) {
  const juce::String notAnImage = juce::Base64::toBase64("hello, not an image", 19);
  const std::vector<std::pair<const char*, nlohmann::json>> cases = {
      {"empty string", ""},
      {"not a data URL", "https://example.com/art.jpg"},
      {"no comma", "data:image/jpeg;base64"},
      {"unsupported type", "data:image/gif;base64,R0lGODlhAQABAAAAACw="},
      {"not base64-encoded", "data:image/jpeg,rawbytes"},
      {"bad base64", "data:image/jpeg;base64,!!!not base64!!!"},
      {"not an image", "data:image/jpeg;base64," + notAnImage.toStdString()},
      {"over the size limit", "data:image/jpeg;base64," + std::string(3 * 1024 * 1024, 'A')},
      {"a number", 42},
      {"an object", nlohmann::json{{"url", "art.jpg"}}},
  };

  for (const auto& [label, image] : cases) {
    SCOPED_TRACE(label);
    TONE3000Processor proc;
    const juce::var res = proc.loadLocalTone("bad", filesOf({namEntry("bad.nam", namWithImage(image))}));
    EXPECT_TRUE(res["error"].isVoid()) << res["error"].toString().toStdString();
    ASSERT_TRUE(waitForChainLoaded(proc));
    const juce::var block = firstToneBlock(proc);
    EXPECT_TRUE(static_cast<bool>(block["loaded"]));
    EXPECT_FALSE(static_cast<bool>(block["loadFailed"]));
    EXPECT_TRUE(artworkOf(proc).isEmpty());
  }
}

TEST(LocalArtworkTest, MissingStashCopyComesBackOnRestore) {
  // A colour no other test uses: this one deletes its stash file.
  const juce::Colour colour(0xff10e0f0);
  const auto jpeg = encodedSquare(colour, false);
  const std::string nam = namWithImage(dataUrlOf(jpeg, "image/jpeg"));

  juce::MemoryBlock saved;
  juce::File cached;
  {
    TONE3000Processor proc;
    proc.loadLocalTone("restore", filesOf({namEntry("restore.nam", nam)}));
    ASSERT_TRUE(waitForChainLoaded(proc));
    cached = juce::URL(artworkOf(proc)).getLocalFile();
    ASSERT_TRUE(cached.existsAsFile());
    proc.getStateInformation(saved);
  }

  ASSERT_TRUE(cached.deleteFile());  // cleared cache

  TONE3000Processor restored;
  restored.setStateInformation(saved.getData(), static_cast<int>(saved.getSize()));
  ASSERT_TRUE(waitForChainLoaded(restored));
  const juce::String url = artworkOf(restored);
  ASSERT_TRUE(url.isNotEmpty()) << "artwork did not come back";
  EXPECT_EQ(juce::URL(url).getLocalFile(), cached);
  EXPECT_TRUE(sameColour(centreOf(url), colour));
}

TEST(LocalArtworkTest, SidecarArtworkTravelsInSavedState) {
  // The saved state carries the artwork's bytes, so neither the model's
  // folder nor the stash copy is needed to show it again.
  const auto dir = freshDir("sidecar-gone");
  ASSERT_TRUE(testFile("a2-amp-test.nam").copyFileTo(dir.getChildFile("plexi.nam")));
  writeBytes(dir.getChildFile("plexi.png"), encodedSquare(juce::Colour(0xfff0e010), true));

  juce::MemoryBlock saved;
  juce::File cached;
  {
    TONE3000Processor proc;
    proc.loadLocalTonePath(dir.getChildFile("plexi.nam"), {});
    ASSERT_TRUE(waitForChainLoaded(proc));
    cached = juce::URL(artworkOf(proc)).getLocalFile();
    ASSERT_TRUE(cached.existsAsFile());
    proc.getStateInformation(saved);
  }
  dir.deleteRecursively();
  ASSERT_TRUE(cached.deleteFile());

  TONE3000Processor restored;
  restored.setStateInformation(saved.getData(), static_cast<int>(saved.getSize()));
  ASSERT_TRUE(waitForChainLoaded(restored));
  EXPECT_TRUE(static_cast<bool>(firstToneBlock(restored)["loaded"]));
  EXPECT_EQ(juce::URL(artworkOf(restored)).getLocalFile(), cached);
  EXPECT_TRUE(sameColour(centreOf(artworkOf(restored)), juce::Colour(0xfff0e010)));
}

TEST(LocalArtworkTest, LostArtworkIsRederivedOnTheNextModelLoad) {
  // No saved state to restore from: the stash copy is deleted under a live
  // block. The next model load finds it gone and re-derives it from the
  // model, or from the image beside the model's original file.
  const auto dir = freshDir("rederive");
  writeBytes(dir.getChildFile("a.nam"), namWithImage(dataUrlOf(encodedSquare(juce::Colour(0xffe02090), false), "image/jpeg")));
  ASSERT_TRUE(testFile("a2-amp-cab-test.nam").copyFileTo(dir.getChildFile("b.nam")));
  writeBytes(dir.getChildFile("b.png"), encodedSquare(juce::Colour(0xff2090e0), true));

  TONE3000Processor proc;
  ASSERT_TRUE(proc.loadLocalTonePath(dir, {})["error"].isVoid());
  ASSERT_TRUE(waitForChainLoaded(proc));
  const juce::String first = artworkOf(proc);
  ASSERT_TRUE(sameColour(centreOf(first), juce::Colour(0xffe02090)));

  const auto switchTo = [&](int index) {
    const juce::var block = firstToneBlock(proc);
    const juce::var model = block["tone"]["models"][index];
    ASSERT_TRUE(proc.switchModel(block["blockId"].toString().toStdString(),
                                 static_cast<int>(model["id"]), model));
    // A switch keeps `loaded` (the old engine plays on until the new one
    // lands), so it is over when the block stops reporting modelLoading.
    const auto deadline = juce::Time::getMillisecondCounter() + 20000;
    while (static_cast<bool>(firstToneBlock(proc)["modelLoading"]) &&
           juce::Time::getMillisecondCounter() < deadline)
      juce::Thread::sleep(20);
    ASSERT_FALSE(static_cast<bool>(firstToneBlock(proc)["modelLoading"]));
  };

  // Gone while the stash copy is missing: b's image, found beside b.nam.
  ASSERT_TRUE(juce::URL(first).getLocalFile().deleteFile());
  switchTo(1);
  EXPECT_TRUE(sameColour(centreOf(artworkOf(proc)), juce::Colour(0xff2090e0)));

  // Present again: switching back keeps it.
  switchTo(0);
  EXPECT_TRUE(sameColour(centreOf(artworkOf(proc)), juce::Colour(0xff2090e0)));
  dir.deleteRecursively();
}

TEST(LocalArtworkTest, EmbeddedImageDoesNotChangeTheSound) {
  // test/files/a2-amp-test-artwork.nam is a2-amp-test.nam with a 512 px
  // JPEG added as metadata.image and nothing else changed.
  const auto engineFor = [](const char* name) {
    juce::MemoryBlock bytes;
    EXPECT_TRUE(testFile(name).loadFileAsData(bytes));
    const auto* begin = static_cast<const char*>(bytes.getData());
    const nlohmann::json config = nlohmann::json::parse(begin, begin + bytes.getSize());
    std::vector<std::unique_ptr<nam::DSP>> instances;
    instances.push_back(nam::get_dsp(config));
    auto engine = std::make_unique<NamEngine>(std::move(instances), 1, 1);
    engine->prepare(512);
    return engine;
  };
  auto plain = engineFor("a2-amp-test.nam");
  auto withArt = engineFor("a2-amp-test-artwork.nam");

  const auto in = makeSine(512 * 40, 220.0, 0.25f);
  juce::AudioBuffer<float> a(2, 512), b(2, 512);
  for (size_t off = 0; off < in.size(); off += 512) {
    for (int ch = 0; ch < 2; ++ch) {
      a.copyFrom(ch, 0, in.data() + off, 512);
      b.copyFrom(ch, 0, in.data() + off, 512);
    }
    plain->process(a);
    withArt->process(b);
    for (int ch = 0; ch < 2; ++ch)
      ASSERT_EQ(std::memcmp(a.getReadPointer(ch), b.getReadPointer(ch), 512 * sizeof(float)), 0)
          << "output differs at sample " << off;
  }

  // And it shows its artwork when loaded from disk.
  TONE3000Processor proc;
  proc.loadLocalTonePath(testFile("a2-amp-test-artwork.nam"), {});
  ASSERT_TRUE(waitForChainLoaded(proc));
  const juce::Image art = juce::ImageFileFormat::loadFrom(juce::URL(artworkOf(proc)).getLocalFile());
  ASSERT_TRUE(art.isValid());
  EXPECT_EQ(art.getWidth(), 512);
  EXPECT_EQ(art.getHeight(), 512);
}

// A photo dropped on a model loaded from disk is written into that .nam as
// its artwork (embedLocalArtwork): a 512 px centre-square JPEG data URL in
// metadata.image, with every other byte of the file left as it was.

namespace {

// A landscape photo: red centre square with blue bands left and right, so a
// correct centre crop comes out all red.
juce::File writePhoto(const juce::File& file, juce::Colour centre, int w = 1200, int h = 800) {
  juce::Image image(juce::Image::RGB, w, h, true);
  image.clear(image.getBounds(), juce::Colours::blue);
  image.clear({(w - h) / 2, 0, h, h}, centre);
  juce::FileOutputStream out(file);
  EXPECT_TRUE(out.openedOk());
  out.setPosition(0);
  out.truncate();
  juce::PNGImageFormat().writeImageToStream(image, out);
  return file;
}

std::string readText(const juce::File& file) {
  juce::MemoryBlock bytes;
  EXPECT_TRUE(file.loadFileAsData(bytes));
  return std::string(static_cast<const char*>(bytes.getData()), bytes.getSize());
}

// The decoded metadata.image of a .nam on disk (invalid when absent).
juce::Image embeddedImageOf(const juce::File& nam) {
  const auto config = nlohmann::json::parse(readText(nam));
  const auto url = config.at("metadata").value("image", std::string());
  const std::string prefix = "data:image/jpeg;base64,";
  if (url.rfind(prefix, 0) != 0)
    return {};
  juce::MemoryOutputStream jpeg;
  EXPECT_TRUE(juce::Base64::convertFromBase64(jpeg, url.substr(prefix.size())));
  return juce::ImageFileFormat::loadFrom(jpeg.getData(), jpeg.getDataSize());
}

bool isMostly(juce::Colour pixel, juce::Colour want) {
  return std::abs(pixel.getRed() - want.getRed()) < 24 &&
         std::abs(pixel.getGreen() - want.getGreen()) < 24 &&
         std::abs(pixel.getBlue() - want.getBlue()) < 24;
}

// Loads `nam` from disk into a fresh slot; the new block's id.
std::string loadFromDisk(TONE3000Processor& proc, const juce::File& nam) {
  const juce::var res = proc.loadLocalTonePath(nam, {});
  EXPECT_TRUE(res["error"].isVoid()) << res["error"].toString().toStdString();
  EXPECT_TRUE(waitForChainLoaded(proc));
  return res["blockId"].toString().toStdString();
}

}  // namespace

TEST(LocalArtworkTest, DroppedPhotoIsSavedIntoTheNamFile) {
  const auto dir = freshDir("drop-photo");
  const juce::File nam = dir.getChildFile("plexi.nam");
  ASSERT_TRUE(testFile("a2-amp-test.nam").copyFileTo(nam));
  const std::string original = readText(nam);
  const juce::File photo = writePhoto(dir.getChildFile("photo.png"), juce::Colours::red);

  juce::MemoryBlock saved;
  juce::File cached;
  {
    TONE3000Processor proc;
    const std::string blockId = loadFromDisk(proc, nam);
    const juce::var res = proc.embedLocalArtwork(blockId, photo);
    ASSERT_TRUE(res["error"].isVoid()) << res["error"].toString().toStdString();
    EXPECT_EQ(res["savedTo"].toString(), juce::String("plexi.nam"));

    // In the file: a 512 px square, cropped from the photo's centre.
    const juce::Image embedded = embeddedImageOf(nam);
    ASSERT_TRUE(embedded.isValid());
    EXPECT_EQ(embedded.getWidth(), 512);
    EXPECT_EQ(embedded.getHeight(), 512);
    EXPECT_TRUE(isMostly(embedded.getPixelAt(4, 4), juce::Colours::red));
    EXPECT_TRUE(isMostly(embedded.getPixelAt(507, 256), juce::Colours::red));

    // Every other byte as it was: the edit is one inserted member.
    std::string edited = readText(nam);
    const size_t at = edited.find("\"image\": ");
    ASSERT_NE(at, std::string::npos);
    const size_t end = edited.find("\", ", at) + 3;
    edited.erase(at, end - at);
    EXPECT_TRUE(edited == original) << "the rest of the file changed";

    // On the tile now, from the stash.
    cached = juce::URL(artworkOf(proc)).getLocalFile();
    ASSERT_TRUE(cached.existsAsFile());
    EXPECT_TRUE(inStash(artworkOf(proc)));
    EXPECT_TRUE(static_cast<bool>(firstToneBlock(proc)["loaded"]));
    proc.getStateInformation(saved);
  }

  {
    // Loading the file again finds it embedded.
    TONE3000Processor proc;
    loadFromDisk(proc, nam);
    EXPECT_EQ(juce::URL(artworkOf(proc)).getLocalFile(), cached);
  }

  // The saved state carries the photo: with the stash copy gone, a restore
  // still shows it.
  ASSERT_TRUE(cached.deleteFile());
  TONE3000Processor restored;
  restored.setStateInformation(saved.getData(), static_cast<int>(saved.getSize()));
  ASSERT_TRUE(waitForChainLoaded(restored));
  EXPECT_EQ(juce::URL(artworkOf(restored)).getLocalFile(), cached);
  EXPECT_TRUE(cached.existsAsFile());
  dir.deleteRecursively();
}

TEST(LocalArtworkTest, SecondPhotoReplacesTheFirst) {
  const auto dir = freshDir("replace-photo");
  const juce::File nam = dir.getChildFile("amp.nam");
  ASSERT_TRUE(testFile("a2-amp-test-artwork.nam").copyFileTo(nam));  // starts with artwork

  TONE3000Processor proc;
  const std::string blockId = loadFromDisk(proc, nam);
  for (const auto colour : {juce::Colours::green, juce::Colours::yellow}) {
    const juce::var res =
        proc.embedLocalArtwork(blockId, writePhoto(dir.getChildFile("photo.png"), colour, 300, 200));
    ASSERT_TRUE(res["error"].isVoid()) << res["error"].toString().toStdString();
    const juce::Image embedded = embeddedImageOf(nam);
    ASSERT_TRUE(embedded.isValid());
    EXPECT_EQ(embedded.getWidth(), 200) << "a small photo isn't upscaled";
    EXPECT_TRUE(isMostly(embedded.getPixelAt(100, 100), colour));
  }
  const std::string text = readText(nam);
  size_t count = 0;
  for (size_t at = text.find("\"image\""); at != std::string::npos; at = text.find("\"image\"", at + 1))
    ++count;
  EXPECT_EQ(count, 1u);
  dir.deleteRecursively();
}

TEST(LocalArtworkTest, DroppedPhotoWorksWithoutExistingMetadata) {
  // Files whose metadata is absent, null or empty get one with the image.
  juce::MemoryBlock bytes;
  ASSERT_TRUE(testFile("a2-amp-test.nam").loadFileAsData(bytes));
  const auto* begin = static_cast<const char*>(bytes.getData());
  const auto base = nlohmann::json::parse(begin, begin + bytes.getSize());

  const std::vector<std::pair<const char*, std::function<void(nlohmann::json&)>>> variants = {
      {"absent", [](nlohmann::json& c) { c.erase("metadata"); }},
      {"null", [](nlohmann::json& c) { c["metadata"] = nullptr; }},
      {"empty", [](nlohmann::json& c) { c["metadata"] = nlohmann::json::object(); }},
  };
  for (const auto& [label, change] : variants) {
    SCOPED_TRACE(label);
    const auto dir = freshDir(juce::String("metadata-") + label);
    nlohmann::json config = base;
    change(config);
    const juce::File nam = dir.getChildFile("amp.nam");
    writeBytes(nam, config.dump(1));

    TONE3000Processor proc;
    const std::string blockId = loadFromDisk(proc, nam);
    const juce::var res =
        proc.embedLocalArtwork(blockId, writePhoto(dir.getChildFile("p.png"), juce::Colours::red));
    ASSERT_TRUE(res["error"].isVoid()) << res["error"].toString().toStdString();
    EXPECT_TRUE(embeddedImageOf(nam).isValid());
    // Still the same model.
    auto after = nlohmann::json::parse(readText(nam));
    after.erase("metadata");
    config.erase("metadata");
    EXPECT_TRUE(after == config);
    dir.deleteRecursively();
  }
}

TEST(LocalArtworkTest, DroppedPhotoDoesNotChangeTheSound) {
  const auto dir = freshDir("drop-sound");
  const juce::File nam = dir.getChildFile("amp.nam");
  ASSERT_TRUE(testFile("a2-amp-test.nam").copyFileTo(nam));
  {
    TONE3000Processor proc;
    const std::string blockId = loadFromDisk(proc, nam);
    ASSERT_TRUE(proc.embedLocalArtwork(blockId, writePhoto(dir.getChildFile("p.png"), juce::Colours::red))["error"].isVoid());
  }

  const auto engineFor = [](const juce::File& file) {
    juce::MemoryBlock bytes;
    EXPECT_TRUE(file.loadFileAsData(bytes));
    const auto* begin = static_cast<const char*>(bytes.getData());
    std::vector<std::unique_ptr<nam::DSP>> instances;
    instances.push_back(nam::get_dsp(nlohmann::json::parse(begin, begin + bytes.getSize())));
    auto engine = std::make_unique<NamEngine>(std::move(instances), 1, 1);
    engine->prepare(512);
    return engine;
  };
  auto plain = engineFor(testFile("a2-amp-test.nam"));
  auto withArt = engineFor(nam);
  const auto in = makeSine(512 * 20, 330.0, 0.25f);
  juce::AudioBuffer<float> a(2, 512), b(2, 512);
  for (size_t off = 0; off < in.size(); off += 512) {
    for (int ch = 0; ch < 2; ++ch) {
      a.copyFrom(ch, 0, in.data() + off, 512);
      b.copyFrom(ch, 0, in.data() + off, 512);
    }
    plain->process(a);
    withArt->process(b);
    for (int ch = 0; ch < 2; ++ch)
      ASSERT_EQ(std::memcmp(a.getReadPointer(ch), b.getReadPointer(ch), 512 * sizeof(float)), 0);
  }
  dir.deleteRecursively();
}

TEST(LocalArtworkTest, DroppedPhotoRefusalsLeaveTheFileAlone) {
  const auto dir = freshDir("drop-refusals");
  const juce::File nam = dir.getChildFile("amp.nam");
  ASSERT_TRUE(testFile("a2-amp-test.nam").copyFileTo(nam));
  const juce::File photo = writePhoto(dir.getChildFile("p.png"), juce::Colours::red);
  const auto errorOf = [](const juce::var& res) { return res["error"].toString(); };

  TONE3000Processor proc;
  const std::string blockId = loadFromDisk(proc, nam);
  const std::string original = readText(nam);

  {
    SCOPED_TRACE("not an image");
    const juce::File junk = dir.getChildFile("junk.png");
    writeBytes(junk, std::string("not a png"));
    EXPECT_EQ(errorOf(proc.embedLocalArtwork(blockId, junk)), juce::String("Couldn't read that photo"));
  }
  {
    SCOPED_TRACE("unsupported type");
    const juce::File gif = dir.getChildFile("p.gif");
    ASSERT_TRUE(photo.copyFileTo(gif));
    EXPECT_EQ(errorOf(proc.embedLocalArtwork(blockId, gif)), juce::String("Drop a .jpg or .png photo"));
  }
  {
    SCOPED_TRACE("no such block");
    EXPECT_EQ(errorOf(proc.embedLocalArtwork("nope", photo)), juce::String("Drop the photo on a model"));
  }
#if !JUCE_WINDOWS
  if (geteuid() != 0) {
    SCOPED_TRACE("read-only file");
    ASSERT_EQ(chmod(nam.getFullPathName().toRawUTF8(), 0444), 0);
    EXPECT_EQ(errorOf(proc.embedLocalArtwork(blockId, photo)), juce::String("amp.nam is read-only"));
    ASSERT_EQ(chmod(nam.getFullPathName().toRawUTF8(), 0644), 0);
  }
#endif
  EXPECT_TRUE(readText(nam) == original);

  {
    SCOPED_TRACE("file changed since it was loaded");
    const std::string changed = original + "\n";
    writeBytes(nam, changed);
    EXPECT_TRUE(errorOf(proc.embedLocalArtwork(blockId, photo)).contains("changed since it was loaded"));
    EXPECT_TRUE(readText(nam) == changed);
  }
  {
    SCOPED_TRACE("model gone from disk");
    ASSERT_TRUE(nam.deleteFile());
    EXPECT_TRUE(errorOf(proc.embedLocalArtwork(blockId, photo)).startsWith("Can't find amp.nam on disk"));
  }
  {
    SCOPED_TRACE("loaded as bytes: no file to write");
    TONE3000Processor other;
    const juce::var res = other.loadLocalTone("a2-amp-test", filesOf({testFileEntry("a2-amp-test.nam")}));
    ASSERT_TRUE(waitForChainLoaded(other));
    EXPECT_TRUE(errorOf(other.embedLocalArtwork(res["blockId"].toString().toStdString(), photo))
                    .startsWith("Can't find"));
  }
  {
    SCOPED_TRACE("an IR");
    TONE3000Processor other;
    const juce::var res = other.loadLocalTonePath(testFile("cab-ir-test.wav"), {});
    ASSERT_TRUE(waitForChainLoaded(other));
    EXPECT_EQ(errorOf(other.embedLocalArtwork(res["blockId"].toString().toStdString(), photo)),
              juce::String("Artwork can only be added to .nam and .pnam models"));
  }
  dir.deleteRecursively();
}

// ".pnam": the same JSON as a parametric .nam under its own ending.

namespace {

constexpr const char* kParametricModel = "parametric-concat-test.nam";

int knobCount(TONE3000Processor& proc) {
  const juce::var specs = firstToneBlock(proc)["namParamSpecs"];
  return specs.isArray() ? specs.size() : 0;
}

juce::String errorOf(const juce::var& result) { return result["error"].toString(); }

double firstKnob(TONE3000Processor& proc) {
  const juce::var values = firstToneBlock(proc)["params"]["namParamValues"];
  return values.isArray() && values.size() > 0 ? static_cast<double>(values[0]) : -1.0;
}

}  // namespace

TEST(PnamTest, LoadsFromDiskInEitherCaseAndAsBytes) {
  const auto dir = freshDir("pnam-single");
  for (const char* name : {"savage.pnam", "LOUD.PNAM", "old_parametric.nam"}) {
    SCOPED_TRACE(name);
    const juce::File file = dir.getChildFile(name);
    ASSERT_TRUE(testFile(kParametricModel).copyFileTo(file));
    TONE3000Processor proc;
    loadFromDisk(proc, file);
    const juce::var block = firstToneBlock(proc);
    EXPECT_TRUE(static_cast<bool>(block["loaded"]));
    EXPECT_EQ(block["tone"]["format"].toString(), juce::String("nam"));
    EXPECT_EQ(block["tone"]["title"].toString(), file.getFileNameWithoutExtension());
    EXPECT_EQ(knobCount(proc), 2);

    // The multi-select route (iOS).
    TONE3000Processor urls;
    const juce::var res = urls.loadLocalToneUrls({juce::URL(file)});
    EXPECT_TRUE(res["error"].isVoid()) << res["error"].toString().toStdString();
    ASSERT_TRUE(waitForChainLoaded(urls));
    EXPECT_EQ(knobCount(urls), 2);
  }
  dir.deleteRecursively();
}

TEST(PnamTest, CountsAsAModelInAFolder) {
  const auto dir = freshDir("pnam-folder");
  // One of each model ending against two IRs: a .pnam left out would lose
  // the folder to the IRs.
  ASSERT_TRUE(testFile("a2-amp-test.nam").copyFileTo(dir.getChildFile("a fixed.nam")));
  ASSERT_TRUE(testFile(kParametricModel).copyFileTo(dir.getChildFile("b knobs.PNAM")));
  ASSERT_TRUE(testFile("cab-ir-test.wav").copyFileTo(dir.getChildFile("c.wav")));
  ASSERT_TRUE(testFile("cab-ir-test-2.wav").copyFileTo(dir.getChildFile("d.wav")));

  TONE3000Processor proc;
  loadFromDisk(proc, dir);
  const juce::var tone = firstToneBlock(proc)["tone"];
  EXPECT_EQ(tone["format"].toString(), juce::String("nam"));
  ASSERT_EQ(tone["models"].size(), 2);
  EXPECT_EQ(tone["models"][0]["name"].toString(), juce::String("a fixed"));
  EXPECT_EQ(tone["models"][1]["name"].toString(), juce::String("b knobs"));
  dir.deleteRecursively();
}

TEST(PnamTest, ReopensFromASavedProjectWithTheFileGone) {
  const auto dir = freshDir("pnam-project");
  const juce::File file = dir.getChildFile("savage.pnam");
  ASSERT_TRUE(testFile(kParametricModel).copyFileTo(file));

  juce::MemoryBlock saved;
  {
    TONE3000Processor proc;
    const std::string blockId = loadFromDisk(proc, file);
    ASSERT_TRUE(proc.setBlockNamParam(blockId, 0, 7.5));
    proc.getStateInformation(saved);
  }
  dir.deleteRecursively();

  TONE3000Processor restored;
  restored.setStateInformation(saved.getData(), static_cast<int>(saved.getSize()));
  ASSERT_TRUE(waitForChainLoaded(restored));
  EXPECT_TRUE(static_cast<bool>(firstToneBlock(restored)["loaded"]));
  EXPECT_EQ(knobCount(restored), 2);
  EXPECT_NEAR(firstKnob(restored), 7.5, 1e-4);
}

TEST(PnamTest, TakesArtworkBesideItAndPhotosDroppedOnIt) {
  const auto dir = freshDir("pnam-art");
  const juce::File file = dir.getChildFile("savage.pnam");
  ASSERT_TRUE(testFile(kParametricModel).copyFileTo(file));
  writeBytes(dir.getChildFile("savage.jpg"), encodedSquare(juce::Colour(0xff30a050), false));
  const juce::File photo = writePhoto(dir.getChildFile("photo.png"), juce::Colours::red);

  TONE3000Processor proc;
  const std::string blockId = loadFromDisk(proc, file);
  EXPECT_TRUE(sameColour(centreOf(artworkOf(proc)), juce::Colour(0xff30a050)));

  const juce::var res = proc.embedLocalArtwork(blockId, photo);
  ASSERT_TRUE(res["error"].isVoid()) << res["error"].toString().toStdString();
  EXPECT_EQ(res["savedTo"].toString(), juce::String("savage.pnam"));
  EXPECT_TRUE(isMostly(embeddedImageOf(file).getPixelAt(256, 256), juce::Colours::red));
  EXPECT_FALSE(dir.getChildFile("savage.nam").exists());

  // The edited file still loads, knobs and all.
  TONE3000Processor again;
  loadFromDisk(again, file);
  EXPECT_EQ(knobCount(again), 2);
  EXPECT_TRUE(isMostly(centreOf(artworkOf(again)), juce::Colours::red));

  ASSERT_TRUE(file.deleteFile());
  EXPECT_TRUE(errorOf(proc.embedLocalArtwork(blockId, photo)).startsWith("Can't find savage.pnam on disk"));
  dir.deleteRecursively();
}

TEST(PnamTest, OtherPlayersFilesAreRefusedByName) {
  const auto dir = freshDir("pnam-foreign");
  const juce::File file = dir.getChildFile("theirs.pnam");
  const auto errorFor = [&](const std::string& text) {
    writeBytes(file, text);
    TONE3000Processor proc;
    const juce::String error = errorOf(proc.loadLocalTonePath(file, {}));
    EXPECT_TRUE(firstToneBlock(proc).isVoid());
    return error;
  };
  const juce::String foreign("This .pnam was made for another player");
  EXPECT_EQ(errorFor(R"({"version":"0.5.4","architecture":"HyperA2","config":{},"weights":[]})"), foreign);
  EXPECT_EQ(errorFor(R"({"version":"0.5.4","architecture":"FiLMA2","config":{},"weights":[]})"), foreign);
  EXPECT_EQ(errorFor(R"({"format":"pnam","version":1,"model":{}})"), foreign);
  EXPECT_EQ(errorFor(R"({"architecture":"HyperWaveNet","config":{"knobs":3},"weights":[]})"), foreign);
  EXPECT_EQ(errorFor(R"([1, 2])"), foreign);
  EXPECT_EQ(errorFor("PK not json"),
            juce::String("This .pnam is damaged or was made for another player"));
  // The same content as a .nam keeps the message it always had.
  writeBytes(dir.getChildFile("x.nam"), std::string("PK not json"));
  TONE3000Processor proc;
  EXPECT_EQ(errorOf(proc.loadLocalTonePath(dir.getChildFile("x.nam"), {})), juce::String("Not a valid NAM file"));
  dir.deleteRecursively();
}
