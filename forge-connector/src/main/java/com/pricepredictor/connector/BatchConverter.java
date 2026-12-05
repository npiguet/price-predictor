package com.pricepredictor.connector;

import com.esotericsoftware.minlog.Log;
import com.pricepredictor.connector.effects.MissingSVarReport;
import com.pricepredictor.connector.effects.ProvenanceSidecar;
import com.pricepredictor.connector.effects.ScriptFile;
import com.pricepredictor.connector.effects.SourceTree;

import java.io.IOException;
import java.io.PrintStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Batch converts all Forge card scripts in a directory tree.
 *
 * <p>Each card produces two files: the converted text and a
 * {@code <name>.provenance.json} sidecar beside it, joining every rendered line
 * back to the runtime traits that produced it. Both come from one render pass,
 * so the sidecar's line indices always describe the file that was written,
 * and both are written together or not at all ({@link AtomicFiles}).
 *
 * <p>A script that fails is a warning on the result, not the end of the run;
 * what the run makes of a failed script is the caller's to decide.
 */
public class BatchConverter {

    private final RulesParser converter = new RulesParser();

    /**
     * Convert every .txt card script under a source tree, writing the converted
     * text with mirrored directory structure and a provenance sidecar beside
     * each card.
     *
     * @param tree which converted source tree this is; it prefixes every
     *             provenance key's script path, because one filename occurs in
     *             more than one tree and must resolve differently in each
     */
    public BatchResult convert(Path cardsPath, Path outputPath, SourceTree tree)
            throws IOException {
        return convert(cardsPath, outputPath, tree, true);
    }

    /**
     * Convert a source tree, optionally writing only the sidecars.
     *
     * <p>Stage four's altered-card tree is the sidecar-only case. An altered card has no
     * oracle text — nobody printed the card — so converting it to prose would
     * put text in the corpus no card has (023 FR-056). The sidecar is still needed,
     * and must come from this parser rather than a reimplementation: a
     * provenance key's {@code index_within_kind} is the trait's position in
     * Forge's own runtime trait list, so only the parser that builds that list
     * can number it the way the collectors will.
     *
     * @param writeConvertedText false to write the sidecar alone, leaving the
     *                           source script in place when {@code outputPath}
     *                           is the source directory
     */
    public BatchResult convert(
            Path cardsPath, Path outputPath, SourceTree tree, boolean writeConvertedText)
            throws IOException {
        // Once, before the loop: without the hook every script would fail on
        // its own, and the run would end as thousands of warnings.
        CopiedFaces.requireHook();
        Job job = new Job(cardsPath, outputPath, tree, writeConvertedText);
        int totalFiles = 0;
        int succeeded = 0;
        List<String> warnings = new ArrayList<>();

        for (Path scriptFile : ScriptFiles.textFilesUnder(cardsPath)) {
            totalFiles++;
            try {
                convertOne(job, scriptFile);
                succeeded++;
            } catch (Throwable t) {
                // Forge's card-rules parser raises AssertionError on
                // malformed scripts as well as IOException/RuntimeException;
                // catch Throwable so one bad fixture can't abort the batch.
                String warning = "[" + cardNameOf(scriptFile) + "] " + describe(t);
                warnings.add(warning);
                Log.warn("BatchConverter", warning);
            }
        }

        // Drained per tree, so the token tree's block never repeats the
        // card tree's entries.
        return new BatchResult(totalFiles, succeeded, warnings,
                converter.missingSVars().drain());
    }

    /** One tree's conversion: where it reads, where it writes, and what. */
    private record Job(Path cardsPath, Path outputPath, SourceTree tree, boolean writeConvertedText) {
    }

    private static String cardNameOf(Path scriptFile) {
        return scriptFile.getFileName().toString().replace(".txt", "");
    }

    /**
     * Convert one script: its text, when asked for, and its sidecar, both
     * from the same render so the sidecar's line indices describe the file.
     * Both are built before either is written, and written together
     * ({@link AtomicFiles}), so a failure anywhere leaves the script's
     * previous pair, or none, never a new text beside an old sidecar.
     */
    private void convertOne(Job job, Path scriptFile) throws IOException {
        List<String> lines = Files.readAllLines(scriptFile);
        Path relativePath = job.cardsPath().relativize(scriptFile);
        // The key's script path is the source path as written, tree
        // included — assembled by the same ScriptFile the collectors name
        // scripts with, so the converter and a collector cannot spell one
        // script two ways.
        String scriptKeyPath = new ScriptFile(job.tree(), relativePath.toString()).key();

        RulesParser.ParsedCard parsed =
                converter.parseScript(lines, scriptKeyPath);
        MultiCard result = parsed.card();

        List<RenderedLine> renderedLines = result.renderLines();
        ProvenanceSidecar sidecar = ProvenanceSidecar.build(
                result.faces().get(0).name(), scriptKeyPath,
                renderedLines, parsed.recorders());

        Path outputFile = job.outputPath().resolve(relativePath);
        List<AtomicFiles.Entry> files = new ArrayList<>(2);
        if (job.writeConvertedText()) {
            files.add(new AtomicFiles.Entry(outputFile, RenderedLine.join(renderedLines)));
        }
        files.add(new AtomicFiles.Entry(sidecarPathFor(outputFile), sidecar.toJson()));

        Files.createDirectories(outputFile.getParent());
        AtomicFiles.write(files);
    }

    /**
     * What went wrong, for the operator: the exception's message, with its type
     * in front, because a bare message does not say whether a script is
     * malformed or the converter is broken, and Forge's parser throws an
     * {@code AssertionError} or a {@code NullPointerException} with no message
     * at all for a script it cannot make a card of.
     */
    static String describe(Throwable t) {
        String message = t.getMessage();
        String type = t.getClass().getSimpleName();
        return message == null || message.isEmpty() ? type : type + ": " + message;
    }

    /** The sidecar beside a converted {@code .txt}, the pairing {@code .npz} uses. */
    public static Path sidecarPathFor(Path convertedTxt) {
        String name = convertedTxt.getFileName().toString();
        String stem = name.endsWith(".txt")
                ? name.substring(0, name.length() - 4) : name;
        return convertedTxt.resolveSibling(stem + ".provenance.json");
    }

    /**
     * What one tree's conversion produced.
     *
     * @param missingSVars every chain reference to an SVar the script never
     *                     defines (024 FR-003): the segment was left out of the
     *                     sidecar's {@code script_text}, and the operator is
     *                     told once, as a block, rather than per card
     */
    public record BatchResult(int totalFiles, int succeeded, List<String> warnings,
                              List<MissingSVarReport.Entry> missingSVars) {

        /**
         * The name of each script that failed, in the order met: what each
         * warning starts with, in brackets.
         */
        public List<String> failedScripts() {
            return warnings.stream()
                    .map(warning -> warning.substring(1, warning.indexOf("] ")))
                    .toList();
        }

        public int warningCount() {
            return warnings.size();
        }

        /** Print the counts for {@code tree}, then each warning under a header. */
        public void report(PrintStream out, SourceTree tree) {
            out.println("  [" + tree.wireName() + "]");
            out.println("  Total files:  " + totalFiles);
            out.println("  Succeeded:    " + succeeded);
            out.println("  Warnings:     " + warningCount());
            if (!warnings.isEmpty()) {
                out.println("\nWarnings:");
                for (String warning : warnings) {
                    out.println("  " + warning);
                }
            }
        }
    }
}
