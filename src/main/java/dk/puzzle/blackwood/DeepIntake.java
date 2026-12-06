package dk.puzzle.blackwood;

import dk.puzzle.gpu.BlackwoodGpuEngine;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * Deep boards the kernel handed back through its capture buffer, which no thread kept as its record.
 *
 * <p>Boards that share their first {@link #PREFIX_STEPS} fill-order cells are siblings: the tail optimizer
 * re-solves the last 20 cells exactly, so they complete to the same result and only one of them is worth
 * scoring. This class keeps a set of the prefixes it has seen, hands back only boards with a new one, and
 * keeps the statistics that say how many deep boards the GPU really visits and how many of them differ.</p>
 *
 * <p>Whether the fresh boards are scored is decided at run time by {@link #scoreMinDepth}: the one-line file
 * {@code logs/deep_score.txt} holding a depth (for example 252) switches scoring on for boards at that depth
 * or deeper, deleting the file switches it off again, and no restart is needed either way.</p>
 */
final class DeepIntake {

    static final int PREFIX_STEPS = 236;
    private static final long SCORE_FILE_RECHECK_MILLIS = 30_000L;

    private final int[] stepBoardIdx;
    private final int memoryCap;
    private final Path scoreFile;
    private final Set<Long> seenPrefixes = new HashSet<>();

    private boolean scoreFileChecked;
    private long lastScoreFileCheck;
    private int cachedScoreMinDepth;

    // statistics since the last summary
    private int launches;
    private long nodes;
    private long stored;
    private long dropped;
    private final long[] arrivals = new long[BlackwoodGpuEngine.DEEP_STATS_SLOTS];
    private final int[] storedByDepth = new int[257];
    private final int[] freshByDepth = new int[257];

    /**
     * @param stepBoardIdx cell index of each fill-order step (the tables' {@code stepBoardIdx})
     * @param memoryCap    prefixes remembered before the set is cleared and starts over
     * @param scoreFile    the run-time switch described above; need not exist
     */
    DeepIntake(int[] stepBoardIdx, int memoryCap, Path scoreFile) {
        this.stepBoardIdx = stepBoardIdx;
        this.memoryCap = memoryCap;
        this.scoreFile = scoreFile;
    }

    /**
     * Takes one launch's capture buffer.
     *
     * @param flat          {@code stored} blocks of {@link BlackwoodGpuEngine#DEEP_STRIDE} ints: 256 packed records, then the depth
     * @param stored        boards in {@code flat}
     * @param arrivalsAtMin forward steps that reached the capture depth this launch, including those that did not fit
     * @param byDepth       forward steps that reached depth {@link BlackwoodGpuEngine#DEEP_STATS_MIN} + i this launch
     * @param nodesTaken    nodes the launch searched
     * @return the boards whose first {@link #PREFIX_STEPS} cells had not been seen before, in buffer order
     */
    List<HarvestSelector.Pick> accept(int[] flat, int stored, int arrivalsAtMin, long[] byDepth, long nodesTaken) {
        if (seenPrefixes.size() > memoryCap) seenPrefixes.clear();
        launches++;
        nodes += nodesTaken;
        for (int i = 0; i < arrivals.length; i++) arrivals[i] += byDepth[i];
        this.stored += stored;
        dropped += Math.max(0, arrivalsAtMin - stored);

        List<HarvestSelector.Pick> fresh = new ArrayList<>();
        for (int i = 0; i < stored; i++) {
            int base = i * BlackwoodGpuEngine.DEEP_STRIDE;
            int depth = flat[base + 256];
            if (depth < 0 || depth > 256) continue; // not a board this class understands
            storedByDepth[depth]++;
            if (seenPrefixes.add(prefixKey(flat, base))) {
                int[] board = java.util.Arrays.copyOfRange(flat, base, base + 256); // only fresh boards are copied
                freshByDepth[depth]++;
                fresh.add(new HarvestSelector.Pick(depth, board));
            }
        }
        return fresh;
    }

    /** Identity of a board's first {@link #PREFIX_STEPS} fill-order cells (piece and rotation); a change detector, not a certificate. */
    long prefixKey(int[] board) {
        return prefixKey(board, 0);
    }

    /** As {@link #prefixKey(int[])}, for the board whose 256 records start at {@code base} in a larger buffer. */
    long prefixKey(int[] buffer, int base) {
        long h = 0x9E3779B97F4A7C15L;
        for (int s = 0; s < PREFIX_STEPS; s++) {
            int rec = buffer[base + stepBoardIdx[s]];
            long v = rec < 0 ? 1023 : (((rec & 0xFF) << 2) | ((rec >> 24) & 3));
            h = (h ^ v) * 0xFF51AFD7ED558CCDL;
            h ^= h >>> 32;
        }
        return h;
    }

    /**
     * The depth up to which fresh boards are scored: 0 (off) unless the score file exists and holds a depth
     * between 240 and 256. Looked at most every 30 seconds.
     */
    int scoreMinDepth(long nowMillis) {
        if (scoreFileChecked && nowMillis - lastScoreFileCheck < SCORE_FILE_RECHECK_MILLIS) {
            return cachedScoreMinDepth;
        }
        scoreFileChecked = true;
        lastScoreFileCheck = nowMillis;
        cachedScoreMinDepth = 0;
        try {
            if (Files.isRegularFile(scoreFile)) {
                int depth = Integer.parseInt(Files.readString(scoreFile).trim());
                if (depth >= 240 && depth <= 256) cachedScoreMinDepth = depth;
            }
        } catch (IOException | NumberFormatException e) {
            cachedScoreMinDepth = 0;
        }
        return cachedScoreMinDepth;
    }

    /** One line describing the launches since the last call, then starts a new interval; null until {@code every} launches have passed. */
    String summaryIfDue(int every, int captureMinDepth) {
        if (launches < every) return null;
        StringBuilder byDepth = new StringBuilder();
        for (int i = 0; i < arrivals.length; i++) {
            byDepth.append(' ').append(BlackwoodGpuEngine.DEEP_STATS_MIN + i).append(':').append(arrivals[i]);
        }
        StringBuilder fresh = new StringBuilder();
        long freshTotal = 0;
        for (int d = 0; d <= 256; d++) {
            if (freshByDepth[d] > 0) {
                fresh.append(' ').append(d).append(':').append(freshByDepth[d]).append('/').append(storedByDepth[d]);
                freshTotal += freshByDepth[d];
            }
        }
        String line = String.format("Deep boards, last %d launches (%.1f G nodes): forward steps reaching each depth [%s ]; stored %d at depth >= %d (%d did not fit); new distinct first-%d-cell prefixes %d%s (depth:new/stored); %d prefixes remembered; scoring %s",
                launches, nodes / 1e9, byDepth, stored, captureMinDepth, dropped, PREFIX_STEPS, freshTotal,
                freshTotal == 0 ? "" : " [" + fresh.toString().trim() + "]", seenPrefixes.size(),
                cachedScoreMinDepth > 0 ? "ON for depth " + cachedScoreMinDepth + " and deeper" : "off");
        launches = 0;
        nodes = 0;
        stored = 0;
        dropped = 0;
        java.util.Arrays.fill(arrivals, 0);
        java.util.Arrays.fill(storedByDepth, 0);
        java.util.Arrays.fill(freshByDepth, 0);
        return line;
    }

    int prefixesRemembered() {
        return seenPrefixes.size();
    }
}
