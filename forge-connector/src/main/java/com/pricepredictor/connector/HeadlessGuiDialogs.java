package com.pricepredictor.connector;

import forge.gui.interfaces.IGuiBase;
import forge.localinstance.skin.FSkinProp;
import forge.localinstance.skin.ISkinImage;

import java.util.List;

/**
 * The dialogs of {@link GuiHeadless}: none is ever shown, and every one that
 * asks for an answer gets an empty one.
 */
abstract class HeadlessGuiDialogs implements IGuiBase {

    @Override public void showBugReportDialog(String title, String text, boolean showExitAppBtn) {}
    @Override public void showImageDialog(ISkinImage image, String message, String title) {}
    // @CodeScene(disable:"Excess Number of Function Arguments")
    @Override public int showOptionDialog(String message, String title, FSkinProp icon, List<String> options, int defaultOption) { return 0; }
    // @CodeScene(disable:"Excess Number of Function Arguments")
    @Override public String showInputDialog(String message, String title, FSkinProp icon, String initialInput, List<String> inputOptions, boolean isNumeric) { return ""; }
    @Override public String showFileDialog(String title, String defaultDir) { return ""; }
}
