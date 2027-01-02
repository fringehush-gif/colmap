// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/ui/options_widget.h"

#include <memory>

#include <gtest/gtest.h>

namespace colmap {
namespace {

class OptionsWidgetTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    qputenv("QT_QPA_PLATFORM", "offscreen");
    static int argc = 1;
    static char program[] = "options_widget_test";
    static char* argv[] = {program, nullptr};
    application_ = std::make_unique<QApplication>(argc, argv);
  }

  static void TearDownTestSuite() { application_.reset(); }

  inline static std::unique_ptr<QApplication> application_;
};

TEST_F(OptionsWidgetTest, PreservesUneditedDoubles) {
  for (const double original : {0.0001, 0.123456, 1e8}) {
    double value = original;
    OptionsWidget widget(nullptr);
    widget.AddOptionDouble(&value, "value", 0.001, 1e7, 0.01, 3);
    widget.WriteOptions();
    EXPECT_EQ(value, original);
    widget.show();
    widget.hide();
    widget.WriteOptions();
    EXPECT_EQ(value, original);
  }
}

TEST_F(OptionsWidgetTest, CommitsDoubleEditsAndReloads) {
  double value = 0.123456;
  OptionsWidget widget(nullptr);
  auto* spinbox = widget.AddOptionDouble(&value, "value", 0.001, 1e7, 0.01, 3);
  const double initial_display = spinbox->value();
  spinbox->setValue(0.75);
  spinbox->hide();
  widget.WriteOptions();
  widget.WriteOptions();
  EXPECT_EQ(value, 0.75);
  spinbox->setValue(initial_display);
  widget.WriteOptions();
  EXPECT_EQ(value, initial_display);

  value = 0.0002;
  widget.ReadOptions();
  widget.WriteOptions();
  EXPECT_EQ(value, 0.0002);
  value = 0.234567;
  widget.WriteOptions();
  EXPECT_EQ(value, 0.234567);
}

TEST_F(OptionsWidgetTest, PreservesAndEditsLogDoubles) {
  for (const double original : {0.0, 3e-5}) {
    double value = original;
    OptionsWidget widget(nullptr);
    auto* spinbox = widget.AddOptionDoubleLog(&value, "value", -1000, 1000);
    EXPECT_EQ(spinbox->value(), original == 0 ? -1000 : -4.52);
    widget.WriteOptions();
    EXPECT_EQ(value, original);
    widget.show();
    widget.hide();
    EXPECT_EQ(value, original);
    spinbox->setValue(-5);
    widget.WriteOptions();
    widget.WriteOptions();
    EXPECT_DOUBLE_EQ(value, 1e-5);
    value = 0;
    widget.ReadOptions();
    widget.WriteOptions();
    EXPECT_EQ(value, 0);
  }
}

}  // namespace
}  // namespace colmap
