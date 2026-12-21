package com.pricepredictor.connector;

import forge.item.PaperCard;
import forge.util.FSerializableFunction;

import java.util.Collection;
import java.util.List;

/**
 * The choices and card lists of {@link GuiHeadless}: none is ever shown, and
 * every choice asked for comes back empty.
 */
abstract class HeadlessGuiChoices extends HeadlessGuiDialogs {

    // @CodeScene(disable:"Excess Number of Function Arguments")
    @Override public <T> List<T> getChoices(String message, int min, int max, Collection<T> choices, Collection<T> selected, FSerializableFunction<T, String> display) { return List.of(); }
    // @CodeScene(disable:"Excess Number of Function Arguments")
    @Override public <T> List<T> order(String title, String top, int remainingObjectsMin, int remainingObjectsMax, List<T> sourceChoices, List<T> destChoices) { return List.of(); }
    @Override public void showCardList(String title, String message, List<PaperCard> list) {}
    @Override public boolean showBoxedProduct(String title, String message, List<PaperCard> list) { return false; }
    @Override public PaperCard chooseCard(String title, String message, List<PaperCard> list) { return null; }
}
