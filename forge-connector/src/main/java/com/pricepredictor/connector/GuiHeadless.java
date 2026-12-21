package com.pricepredictor.connector;

import forge.gamemodes.match.HostedMatch;
import forge.gui.download.GuiDownloadService;
import forge.gui.interfaces.IGuiGame;
import org.jupnp.UpnpServiceConfiguration;

import java.io.IOException;
import java.net.URISyntaxException;
import java.util.function.Consumer;

/**
 * Headless IGuiBase stub — satisfies the interface without any UI. Its
 * dialogs ({@link HeadlessGuiDialogs}), choices ({@link HeadlessGuiChoices})
 * and media ({@link HeadlessGuiMedia}) are stubbed in the classes it extends.
 */
public class GuiHeadless extends HeadlessGuiMedia {

    private final String assetsDir;

    public GuiHeadless(String assetsDir) {
        this.assetsDir = assetsDir;
    }

    @Override public boolean isRunningOnDesktop() { return false; }
    @Override public boolean isLibgdxPort() { return false; }
    @Override public boolean hasNetGame() { return false; }
    @Override public String getCurrentVersion() { return ""; }
    @Override public String getAssetsDir() { return assetsDir; }
    @Override public void invokeInEdtNow(Runnable runnable) { runnable.run(); }
    @Override public void invokeInEdtLater(Runnable runnable) { runnable.run(); }
    @Override public void invokeInEdtAndWait(Runnable proc) { proc.run(); }
    @Override public boolean isGuiThread() { return false; }
    @Override public void download(GuiDownloadService service, Consumer<Boolean> callback) {}
    @Override public int getAvatarCount() { return 0; }
    @Override public int getSleevesCount() { return 0; }
    @Override public void copyToClipboard(String text) {}
    @Override public void browseToUrl(String url) throws IOException, URISyntaxException {}
    @Override public void showSpellShop() {}
    @Override public void showBazaar() {}
    @Override public IGuiGame getNewGuiGame() { return null; }
    @Override public HostedMatch hostMatch() { return null; }
    @Override public void runBackgroundTask(String message, Runnable task) {}
    @Override public String encodeSymbols(String str, boolean formatReminderText) { return ""; }
    @Override public void preventSystemSleep(boolean preventSleep) {}
    @Override public float getScreenScale() { return 0; }
    @Override public UpnpServiceConfiguration getUpnpPlatformService() { return null; }
}
