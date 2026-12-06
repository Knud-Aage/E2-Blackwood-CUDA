package dk.puzzle.blackwood;

import dk.puzzle.core.PieceLoader;
import dk.puzzle.io.drive.DriveUploader;
import dk.puzzle.gpu.BlackwoodGpuEngine;
import dk.puzzle.model.PieceInventory;
import dk.puzzle.tools.HoleSolver;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;

import java.io.IOException;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.time.LocalTime;
import java.time.ZoneId;
import java.time.format.DateTimeFormatter;
import java.time.format.DateTimeParseException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Standalone launcher for the GPU-native Blackwood kernel ({@code SolveBlackwoodKernel.cu}),
 * mirroring {@link BlackwoodSolver}'s own standalone-launcher convention (own {@code main()}, no
 * GUI/{@code StartupDialog} wiring -- see {@code run-blackwood.cmd}).
 *
 */
public class BlackwoodGpuRunner {

    private static final Logger logger = LogManager.getLogger(BlackwoodGpuRunner.class);

    private static final String PIECES_PATH = "src/main/resources/JBlackwood_Pieces.txt";
      private static final Path COMPLETED_LINKS_LOG = Path.of("logs", "gpu_completed_links.log");
    private static final int SAVE_THRESHOLD = 190; // matches BlackwoodSolver's own default, for direct comparability
    private static final int NUM_THREADS_DEFAULT = 1024;
    private static final int NUM_THREADS = parseIntEnv("ETERNITY_GPU_NUM_THREADS", NUM_THREADS_DEFAULT);
    // True only when ETERNITY_GPU_NUM_THREADS came from the environment. A launch that bypasses
    // run-gpu.cmd (e.g. invoking `java -cp ...` directly, as when restarting from an inspected
    // process command line, which shows arguments but never env vars) silently falls back to the
    // conservative NUM_THREADS_DEFAULT instead of the production-tuned 16384 -- see the startup
    // warning below, added after exactly that happened.
    private static final boolean NUM_THREADS_EXPLICIT = isEnvSet("ETERNITY_GPU_NUM_THREADS");
    private static final long INITIAL_STEP_BUDGET = 1_000_000L;
    // The budget is never halved below this. ETERNITY_GPU_MIN_STEP_BUDGET (2026-11-21): at 250,000 a launch takes about 4.7 s,
    // above the 4 s needed to double again, so after a restart the budget sat at 250,000 for about 45 min at ~5% fewer nodes/s.
    private static final long MIN_STEP_BUDGET = Math.max(1_000L, parseLongEnv("ETERNITY_GPU_MIN_STEP_BUDGET", 1_000L));
    private static final long FAST_LAUNCH_MILLIS = 4_000L;  // below this, double the budget next launch
    private static final long SLOW_LAUNCH_MILLIS = 10_000L; // above this, halve it
    private static final long DEFAULT_EPOCH_LAUNCHES = 20_000L;
    // Launches between two epoch boundaries (tables re-randomised, all thread state reset). ETERNITY_GPU_EPOCH_LAUNCHES overrides
    // the default so shorter epochs can be tried without a rebuild.
    private static final long EPOCH_LAUNCHES = validEpochLaunches(parseLongEnv("ETERNITY_GPU_EPOCH_LAUNCHES", DEFAULT_EPOCH_LAUNCHES));
     private static final int NUM_TABLE_VARIANTS = parseIntEnv("ETERNITY_GPU_TABLE_VARIANTS", 16);
    private static final boolean SHARED_CACHE_ENABLED =
            !"false".equalsIgnoreCase(System.getenv("ETERNITY_GPU_SHARED_CACHE"));
    // The run resumes its high score from the deepest save in the save folder. Saves from before the GPU job went single-break (2026-10-25
    // 22:57:31, local time) were found by the double-break search, which places one more piece than a single-break search reaches (no
    // single-break launch has been deeper than 252, the folder holds a double-break 256), so a single-break run does not count them.
    // ETERNITY_GPU_HIGHSCORE_SINCE overrides the start (an ISO date or date-time in local time; "none" counts every save); a double-break
    // run counts every save.
    private static final String SINGLE_BREAK_SINCE = "2026-10-25T22:57:31";
    private static final Instant HIGH_SCORE_SINCE =
            highScoreSince(System.getenv("ETERNITY_GPU_HIGHSCORE_SINCE"), BwUtil.DOUBLE_BREAK_ENABLED);

    private static int parseIntEnv(String name, int defaultValue) {
        String v = System.getenv(name);
        if (v == null || v.isBlank()) return defaultValue;
        try {
            return Integer.parseInt(v.trim());
        } catch (NumberFormatException e) {
            System.err.println("Ignoring invalid " + name + "=" + v + ", using default " + defaultValue);
            return defaultValue;
        }
    }

    private static long parseLongEnv(String name, long defaultValue) {
        String v = System.getenv(name);
        if (v == null || v.isBlank()) return defaultValue;
        try {
            return Long.parseLong(v.trim());
        } catch (NumberFormatException e) {
            System.err.println("Ignoring invalid " + name + "=" + v + ", using default " + defaultValue);
            return defaultValue;
        }
    }

    // The boundary test in main() is `launchCounter % EPOCH_LAUNCHES == 0`. Zero would throw an ArithmeticException on the very first
    // launch (and the supervisor would restart the crashing JVM every 30 s) and a negative value is meaningless, so both fall back.
    static long validEpochLaunches(long requested) {
        if (requested >= 1) return requested;
        System.err.println("Ignoring invalid ETERNITY_GPU_EPOCH_LAUNCHES=" + requested + ", using default " + DEFAULT_EPOCH_LAUNCHES);
        return DEFAULT_EPOCH_LAUNCHES;
    }

    // 2026-10-20: 12 -> 13 without hints. With an 11 on disk the window "within 1 of the best" shrinks to 12 and the cleanup
    // would delete every 13; every board of 13 conflicts or fewer is now kept permanently. Mirror any change in
    // BlackwoodSolver.java (both repos) and Util.cs.
    private static int alwaysSaveAtOrBelow() {
        return parseIntEnv("ETERNITY_SAVE_FLOOR", BlackwoodSolver.NON_CENTER_HINTS_ENABLED ? 18 : 13);
    }

    private static boolean isEnvSet(String name) {
        String v = System.getenv(name);
        return v != null && !v.isBlank();
    }

    // Trials for HoleSolver's completion pass when scoring a candidate save. Matches the C#
    // solver's own established choice (Util.cs's TryLabelWithConflictCount) rather than
    // HoleSolver's much heavier 200,000-trial CLI default.
    private static final int SCORING_TRIALS = 5000;
    private static final int HARVEST_INTERVAL = 300;
    // Each harvest scores the HARVEST_SAMPLE deepest new boards, deepest first, on a background thread
    // (HarvestScorer) while the GPU keeps running, plus any further new board at EXTRA_MIN_DEPTH or deeper.
    // Zero means no limit: everything down to SCORING_MIN_DEPTH, which is thousands of boards per harvest.
    private static final int HARVEST_SAMPLE = parseIntEnv("ETERNITY_GPU_HARVEST_SAMPLE", 20);
    // Depth-250 boards are most of what gets scored, yet only about 1 in 100 completes to 14 conflicts or fewer
    // (3.6% at 251, 15% at 252). Even so, 9 of the 16 distinct 12-conflict boards found by Sep 2026 first appeared
    // at depth 248-250, so a cut at 251 would have thrown away most of the best results. The default therefore
    // equals SCORING_MIN_DEPTH: every new board at 248 or deeper is scored. The scoring queue has 20,000 slots
    // (SCORING_QUEUE_CAPACITY) and has never dropped a board for lack of room, so the cost is queue lag, not lost
    // boards: a harvest queues a few hundred boards in steady state (a few thousand for the first harvests after a
    // restart from a checkpoint) and the scorer gets through about 100 boards a minute. Raise
    // ETERNITY_GPU_EXTRA_MIN_DEPTH to trade coverage for less scoring work.
    private static final int EXTRA_MIN_DEPTH = parseIntEnv("ETERNITY_GPU_EXTRA_MIN_DEPTH", 248);
    // Never scored below this depth: roughly one board in a thousand completes to 14 conflicts or fewer
    // at 248, and shallower than that almost none.
    private static final int SCORING_MIN_DEPTH = parseIntEnv("ETERNITY_GPU_SCORE_MIN_DEPTH", 248);
    // Boards waiting for a scoring turn (about 1 KB each); beyond this the shallowest are dropped.
    private static final int SCORING_QUEUE_CAPACITY = parseIntEnv("ETERNITY_GPU_SCORE_QUEUE", 20_000);
    private static final int SCORING_REPORT_EVERY = 100;
    // Every scored board gets a log line with its Bucas link (about 1.4 KB each, thousands an hour).
    // Boards ending above this many conflicts are left out of the log and only counted in the summary
    // lines; every scored board goes into SCORED_BOARDS_LOG either way.
    private static final int BOARD_LOG_MAX_CONFLICTS = parseIntEnv("ETERNITY_GPU_BOARD_LOG_MAX_CONFLICTS", 99);
    private static final Path SCORED_BOARDS_LOG = Path.of("logs", "gpu_scored_boards.tsv");
    // Deep-board intake (see DeepIntake). The kernel counts every forward step that reaches depth 249 or more
    // and hands back the boards at DEEP_CAPTURE_MIN_DEPTH or deeper, most of which no thread keeps as its record.
    // They are only counted and de-duplicated by default; writing a depth (say 252) into DEEP_SCORE_FILE makes the
    // boards at that depth or deeper get scored too, and deleting the file stops it, with no restart. A depth of 0 in the
    // environment variable turns the whole thing off.
    private static final int DEEP_CAPTURE_MIN_DEPTH = parseIntEnv("ETERNITY_GPU_DEEP_MIN_DEPTH", 250);
    // Forces a thread to abandon its current attempt (same restart as genuine exhaustion) once it has spent
    // more than this many nodes on it, however many launches that took. 0 (default) is off -- an attempt only
    // ever ends on exhaustion or a solved board. Experimental: see DeepIntake's finding that new distinct
    // first-236-cell prefixes appear only at the shallowest captured depth, never deeper, no matter how long a
    // run goes on -- the theory here is that a very long-lived attempt keeps revisiting the same territory
    // rather than finding new deep boards, and forcing a fresh random start periodically might change that.
    private static final long ATTEMPT_NODE_CAP = parseLongEnv("ETERNITY_GPU_ATTEMPT_NODE_CAP", 0L);
    private static final int DEEP_CAPTURE_CAPACITY = parseIntEnv("ETERNITY_GPU_DEEP_CAPACITY", 2048);
    private static final int DEEP_REPORT_LAUNCHES = parseIntEnv("ETERNITY_GPU_DEEP_REPORT_LAUNCHES", 100);
    private static final int DEEP_PREFIX_MEMORY_CAP = 2_000_000;
    private static final Path DEEP_SCORE_FILE = Path.of("logs", "deep_score.txt");
    // This runner never seeds: every attempt starts from a random corner, also right after a restart (decided 2026-12-04). Seeded runs gave less
    // than half the boards of 14 conflicts or fewer per node (see README). The checkpoint below is therefore only ever written, never read back:
    // it is a look at the deepest boards in flight, and its log line tells the restart scripts when a harvest has been taken.
    private static final String CHECKPOINT_DIR_NAME = "checkpoint";
    private static final int CHECKPOINT_SAMPLE = 50;
    private static final int CHECKPOINT_MIN_DEPTH = 245;
    private static final int HARVEST_MEMORY_CAP = 200_000;
    /** Works out which of the population's boards are new since the last harvest. */
    private static final HarvestSelector harvestSelector =
            new HarvestSelector(SCORING_MIN_DEPTH, HARVEST_MEMORY_CAP, BlackwoodGpuRunner::fingerprintOf, Set.of());
    /** Feeds the scoring thread; set once in main before the first launch. */
    private static HarvestScorer harvestScorer;
    /** Created with the first candidate tables, which is when the fill order becomes known. */
    private static DeepIntake deepIntake;
    // Only the scoring thread touches these (see scoreHarvested).
    private static final List<Integer> reportedConflicts = new ArrayList<>();
    private static int reportedShallowest = Integer.MAX_VALUE;
    private static int reportedDeepest = 0;
    private static final Set<String> savedCompletedBoards = new HashSet<>();
    /** One hex SHA-256 per line, appended as boards are saved. */
    private static final String SAVED_BOARDS_INDEX = ".saved_completed_boards";

    public static void main(String[] args) throws Exception {
        String configuredDir = System.getenv("ETERNITY_GPU_SOLUTIONS_DIR");
        Path outputDir = (configuredDir == null || configuredDir.isBlank())
                ? Path.of(System.getProperty("user.home"), "EternitySolutions_GPU")
                : Path.of(configuredDir);

        BlackwoodSolver solver = new BlackwoodSolver(SAVE_THRESHOLD, outputDir, 1, PIECES_PATH);

        List<BwPiece> pieces = BwUtil.getPieces(PIECES_PATH);
        BwPiece[] pieceByNumber = new BwPiece[257];
        for (BwPiece p : pieces) {
            pieceByNumber[p.pieceNumber()] = p;
        }
        // Separate from BwGpuTables' Blackwood-raw packing -- this is HoleSolver's own
        // PieceInventory, needed to run its actual completion logic in-process below.
        PieceInventory inventory = new PieceInventory(PieceLoader.loadPieces());

        harvestScorer = new HarvestScorer(
                (depth, board) -> scoreHarvested(depth, board, pieceByNumber, inventory, outputDir),
                SCORING_QUEUE_CAPACITY, "harvest-scorer");
        harvestScorer.start();
        logger.info("Each harvest scores the {} deepest new boards (plus any further board at depth {} or deeper, never below depth {}) on a background thread, deepest first (queue capacity {})",
                HARVEST_SAMPLE, EXTRA_MIN_DEPTH, SCORING_MIN_DEPTH, SCORING_QUEUE_CAPACITY);

        BlackwoodGpuEngine engine = new BlackwoodGpuEngine();
        engine.setSharedCacheEnabled(SHARED_CACHE_ENABLED);
        engine.configureAttemptNodeCap(ATTEMPT_NODE_CAP);
        long launchCounter = 0;
        int currentHighScore = scanExistingHighScore(outputDir);
        long stepBudget = Math.max(MIN_STEP_BUDGET, INITIAL_STEP_BUDGET);
        loadSavedBoardIndex(outputDir);

        logger.info("BlackwoodGpuRunner starting. numThreads={}, initialStepBudget={}, minStepBudget={}, saveThreshold={}, epochLaunches={}, tableVariants={}, resumedHighScore={}, seedingEnabled={}, sharedCacheEnabled={}, nonCenterHintsEnabled={}, breakIndexesAllowed={}, attemptNodeCap={}, highScoreSince={}",
                NUM_THREADS, stepBudget, MIN_STEP_BUDGET, SAVE_THRESHOLD, EPOCH_LAUNCHES, NUM_TABLE_VARIANTS, currentHighScore, false, SHARED_CACHE_ENABLED,
                BlackwoodSolver.NON_CENTER_HINTS_ENABLED, java.util.Arrays.toString(BwUtil.BREAK_INDEXES_ALLOWED),
                ATTEMPT_NODE_CAP > 0 ? ATTEMPT_NODE_CAP : "off",
                HIGH_SCORE_SINCE == null ? "all saves" : LocalDateTime.ofInstant(HIGH_SCORE_SINCE, ZoneId.systemDefault()));
        if (!NUM_THREADS_EXPLICIT) {
            logger.warn("ETERNITY_GPU_NUM_THREADS is not set -- running with the conservative code "
                    + "default of {} threads, not the production-tuned 16384 (see README). Launch via "
                    + "run-gpu.cmd, or set the env var explicitly, unless this is intentional.",
                    NUM_THREADS_DEFAULT);
        }

        int[] lastThreadDepths = null; // set after every launch; used to harvest right before a reset wipes it

        while (true) {
            if (launchCounter % EPOCH_LAUNCHES == 0) {
                solver.prepare();
                BwGpuTables.MultiVariantTableSet tables = BwGpuTables.buildVariants(solver, NUM_TABLE_VARIANTS);
                engine.uploadTables(tables);
                if (deepIntake == null && DEEP_CAPTURE_MIN_DEPTH > 0) {
                    deepIntake = new DeepIntake(tables.stepBoardIdx(), DEEP_PREFIX_MEMORY_CAP, DEEP_SCORE_FILE);
                    engine.configureDeepCapture(DEEP_CAPTURE_MIN_DEPTH, DEEP_CAPTURE_CAPACITY);
                    logger.info("Deep-board intake on: forward steps reaching depth {}+ are counted, boards at depth {}+ are stored (up to {} per launch); scoring is off until {} holds a depth",
                            BlackwoodGpuEngine.DEEP_STATS_MIN, DEEP_CAPTURE_MIN_DEPTH, DEEP_CAPTURE_CAPACITY, DEEP_SCORE_FILE);
                }
                if (lastThreadDepths != null) {
                    // Queue what the outgoing population holds before the reset erases it; the
                    // last regular harvest is up to HARVEST_INTERVAL launches old.
                    harvestPopulation(engine, lastThreadDepths);
                    writeCheckpoint(engine, lastThreadDepths, pieceByNumber, outputDir);
                }
                engine.resetEpoch(); // every thread starts again from a random corner; the engine cannot be given seeds
                logger.info("Epoch boundary at launch {}: tables refreshed, 0 seed board(s) active, all thread state reset", launchCounter);
            }

            long seedBase = System.nanoTime() ^ (launchCounter++ * 0x9E3779B97F4A7C15L);
            int[] bestBoardOut = new int[256];

            long launchStartNanos = System.nanoTime();
            BlackwoodGpuEngine.GpuResult result =
                    engine.runBlackwoodDfs(seedBase, stepBudget, NUM_THREADS, currentHighScore, bestBoardOut);
            long launchMillis = (System.nanoTime() - launchStartNanos) / 1_000_000L;
            lastThreadDepths = result.threadDepths();

            // Population depth stats: runBlackwoodDfs has always returned per-thread depths and
            // this loop always discarded them. They are the direct read-out of whether threads are
            // accumulating sustained depth or being repeatedly knocked back to shallow water --
            // exactly the signal that showed the old 60-launch epoch was halving mean depth.
            logger.info("Launch {}: {} threads, stepBudget={}, {} ms, nodesTaken={}, newHighScore={}, solved={}, depth[{}]",
                    launchCounter, NUM_THREADS, stepBudget, launchMillis,
                    result.nodesTaken(), result.newHighScore(), result.solved(),
                    describeDepths(result.threadDepths()));

            if (deepIntake != null) handleDeepCapture(engine.lastDeepCapture(), result.nodesTaken());

            if (result.newHighScore() > currentHighScore || result.solved()) {
                currentHighScore = result.newHighScore();
                if (currentHighScore >= SAVE_THRESHOLD) {
                    trySave(bestBoardOut, currentHighScore, pieceByNumber, inventory, outputDir);
                }
            }

            // Depth records are rare once the run is warm, so this -- not the branch above -- is what
            // actually finds good boards.
            if (launchCounter % HARVEST_INTERVAL == 0) {
                harvestPopulation(engine, result.threadDepths());
                writeCheckpoint(engine, result.threadDepths(), pieceByNumber, outputDir);
            }

            if (launchMillis < FAST_LAUNCH_MILLIS) {
                stepBudget = stepBudget * 2;
            } else if (launchMillis > SLOW_LAUNCH_MILLIS) {
                stepBudget = Math.max(MIN_STEP_BUDGET, stepBudget / 2);
            }
        }
    }

    static String sha256Hex(String s) {
        try {
            byte[] digest = java.security.MessageDigest.getInstance("SHA-256")
                    .digest(s.getBytes(java.nio.charset.StandardCharsets.UTF_8));
            StringBuilder sb = new StringBuilder(digest.length * 2);
            for (byte b : digest) {
                sb.append(Character.forDigit((b >> 4) & 0xF, 16)).append(Character.forDigit(b & 0xF, 16));
            }
            return sb.toString();
        } catch (java.security.NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 unavailable", e); // every JRE ships it
        }
    }

    /**
     * Repopulates {@link #savedCompletedBoards} from disk so boards found in an earlier run are not
     * saved and uploaded again. A missing or unreadable index is not fatal -- it just means this run
     * starts with no memory, which is exactly the old behaviour.
     */
    private static void loadSavedBoardIndex(Path outputDir) {
        Path index = outputDir.resolve(SAVED_BOARDS_INDEX);
        if (!Files.isRegularFile(index)) {
            logger.info("No saved-board index at {} yet; duplicate suppression starts empty", index);
            return;
        }
        try {
            List<String> lines = Files.readAllLines(index);
            for (String line : lines) {
                String trimmed = line.trim();
                if (!trimmed.isEmpty()) savedCompletedBoards.add(trimmed);
            }
            logger.info("Loaded {} previously saved board fingerprint(s) from {}", savedCompletedBoards.size(), index);
        } catch (IOException e) {
            logger.warn("Could not read saved-board index {}; duplicate suppression starts empty", index, e);
        }
    }

    /** Never fatal: failing to record a fingerprint costs a future duplicate, not the saved board. */
    private static void appendSavedBoardHash(Path outputDir, String hash) {
        try {
            Files.writeString(outputDir.resolve(SAVED_BOARDS_INDEX), hash + System.lineSeparator(),
                    java.nio.file.StandardOpenOption.CREATE, java.nio.file.StandardOpenOption.APPEND);
        } catch (IOException e) {
            logger.warn("Could not append to saved-board index; this board may be re-saved after a restart", e);
        }
    }

    /**
     * Writes the deepest in-flight (not yet completed) thread boards to fixed slot0..slot(N-1) files,
     * overwritten in place each time. Nothing in this program reads them back (see CHECKPOINT_DIR_NAME).
     */
    private static void writeCheckpoint(BlackwoodGpuEngine engine, int[] threadDepths,
                                        BwPiece[] pieceByNumber, Path outputDir) {
        try {
            int numThreads = threadDepths.length;
            int[] allBoards = engine.readThreadBestBoards(numThreads);

            Integer[] order = new Integer[numThreads];
            for (int i = 0; i < numThreads; i++) order[i] = i;
            java.util.Arrays.sort(order, (a, b) -> Integer.compare(threadDepths[b], threadDepths[a]));

            Path dir = outputDir.resolve(CHECKPOINT_DIR_NAME);
            Files.createDirectories(dir);
            int written = 0;
            for (int idx = 0; idx < order.length && written < CHECKPOINT_SAMPLE; idx++) {
                int t = order[idx];
                if (threadDepths[t] < CHECKPOINT_MIN_DEPTH) break; // sorted deepest-first; nothing deeper remains
                int[] board = java.util.Arrays.copyOfRange(allBoards, t * 256, (t + 1) * 256);
                BwRotatedPiece[] rotatedBoard = new BwRotatedPiece[256];
                for (int i = 0; i < 256; i++) {
                    rotatedBoard[i] = (board[i] == -1) ? BwRotatedPiece.EMPTY : BwGpuTables.unpack(board[i]);
                }
                String boardString = BwUtil.buildBoardString(rotatedBoard, pieceByNumber);
                Files.writeString(dir.resolve("slot" + written + ".txt"), boardString);
                written++;
            }
            for (int i = written; i < CHECKPOINT_SAMPLE; i++) {
                Files.deleteIfExists(dir.resolve("slot" + i + ".txt"));
            }
            if (written > 0) {
                logger.info("Checkpoint: saved {} in-flight board(s) (deepest {})",
                        written, threadDepths[order[0]]);
            }
        } catch (Exception e) {
            logger.warn("Checkpoint write failed; the search is not affected", e);
        }
    }

    /**
     * min/mean/max alone can't answer the question that actually matters mid-run -- "how much of the
     * population is still near the high score, and how much has fallen back?" A mean of 246 is the
     * same whether one thread sits at 250 and the rest at 246, or thousands are at 249-250 and a
     * long tail drags it down. So this also reports how many threads are within 0/1/2/5 of the
     * deepest thread this launch. Costs nothing: threadDepths is already returned every launch.
     */
    private static String describeDepths(int[] depths) {
        if (depths == null || depths.length == 0) return "n/a";
        int min = Integer.MAX_VALUE, max = Integer.MIN_VALUE;
        long sum = 0;
        for (int d : depths) {
            if (d < min) min = d;
            if (d > max) max = d;
            sum += d;
        }
        int atMax = 0, within1 = 0, within2 = 0, within5 = 0;
        for (int d : depths) {
            if (d == max) atMax++;
            if (d >= max - 1) within1++;
            if (d >= max - 2) within2++;
            if (d >= max - 5) within5++;
        }
        int n = depths.length;
        return String.format("min=%d mean=%.1f max=%d | at max:%d (%.1f%%) within1:%d (%.1f%%) within2:%d (%.1f%%) within5:%d (%.1f%%)",
                min, (double) sum / n, max,
                atMax, 100.0 * atMax / n,
                within1, 100.0 * within1 / n,
                within2, 100.0 * within2 / n,
                within5, 100.0 * within5 / n);
    }

    private static final Pattern LABELLED_NAME = Pattern.compile("^Errors(\\d+)_Base(\\d+)_.*_RawBoard\\.txt$");
    private static final Pattern LEGACY_NAME = Pattern.compile("^(\\d+)_[0-9a-fA-F-]+_\\d+\\.txt$");

    static int scanExistingHighScore(Path outputDir) {
        return scanExistingHighScore(outputDir, HIGH_SCORE_SINCE);
    }

    /** The deepest depth in the save names, counting only files last written at or after {@code since} (null = every file). */
    static int scanExistingHighScore(Path outputDir, Instant since) {
        if (!Files.isDirectory(outputDir)) return 0;
        int max = 0;
        try (DirectoryStream<Path> stream = Files.newDirectoryStream(outputDir)) {
            for (Path p : stream) {
                String name = p.getFileName().toString();
                int depth;
                Matcher labelled = LABELLED_NAME.matcher(name);
                Matcher legacy = LEGACY_NAME.matcher(name);
                if (labelled.matches()) {
                    depth = Integer.parseInt(labelled.group(2));
                } else if (legacy.matches()) {
                    depth = Integer.parseInt(legacy.group(1));
                } else {
                    continue;
                }
                if (depth > max && writtenSince(p, since)) max = depth;
            }
        } catch (IOException e) {
            logger.warn("Could not scan {} for existing saves, starting currentHighScore from 0", outputDir, e);
            return 0;
        }
        return max;
    }

    private static boolean writtenSince(Path file, Instant since) {
        if (since == null) return true;
        try {
            return !Files.getLastModifiedTime(file).toInstant().isBefore(since);
        } catch (IOException e) {
            return false; // gone or unreadable: not a save to resume from
        }
    }

    /**
     * The earliest save time that counts towards the resumed high score, or null when every save counts. A setting wins ("none" = every
     * save, an unreadable one is reported and ignored); without one a single-break run ignores the saves from before the switch to
     * single-break and a double-break run counts them all.
     */
    static Instant highScoreSince(String setting, boolean doubleBreak) {
        if (setting != null && !setting.isBlank()) {
            String v = setting.trim();
            if (v.equalsIgnoreCase("none")) return null;
            try {
                LocalDateTime t = v.contains("T") ? LocalDateTime.parse(v) : LocalDate.parse(v).atStartOfDay();
                return t.atZone(ZoneId.systemDefault()).toInstant();
            } catch (DateTimeParseException e) {
                System.err.println("Ignoring invalid ETERNITY_GPU_HIGHSCORE_SINCE=" + setting + ", using the default");
            }
        }
        return doubleBreak ? null : LocalDateTime.parse(SINGLE_BREAK_SINCE).atZone(ZoneId.systemDefault()).toInstant();
    }

    /** The {@code sample} deepest picks, then every further pick at {@code extraMinDepth} or deeper; deepest first. A sample of 0 keeps them all. */
    static List<HarvestSelector.Pick> pickForScoring(List<HarvestSelector.Pick> picks, int sample, int extraMinDepth) {
        List<HarvestSelector.Pick> sorted = new ArrayList<>(picks);
        sorted.sort(Comparator.comparingInt(HarvestSelector.Pick::depth).reversed());
        if (sample <= 0) return sorted;
        int end = Math.min(sample, sorted.size());
        while (end < sorted.size() && sorted.get(end).depth() >= extraMinDepth) end++;
        return new ArrayList<>(sorted.subList(0, end));
    }

    /**
     * Hands every board the population has not yet shown to the scoring thread. This is only the
     * cheap part (one copy of the thread boards plus a hash per thread): the ~1 s per board of
     * actually completing and scoring one happens off this thread, so the GPU is never kept waiting.
     */
    private static void harvestPopulation(BlackwoodGpuEngine engine, int[] threadDepths) {
        try {
            int[] allBoards = engine.readThreadBestBoards(threadDepths.length);
            HarvestSelector.Selection selection = harvestSelector.select(allBoards, threadDepths);
            List<HarvestSelector.Pick> chosen = pickForScoring(selection.picks(), HARVEST_SAMPLE, EXTRA_MIN_DEPTH);

            int dropped = 0;
            int shallowest = Integer.MAX_VALUE;
            int deepest = 0;
            for (HarvestSelector.Pick pick : chosen) {
                dropped += harvestScorer.submit(pick.depth(), pick.board());
                shallowest = Math.min(shallowest, pick.depth());
                deepest = Math.max(deepest, pick.depth());
            }
            if (!selection.picks().isEmpty() || selection.seedReplays() > 0) {
                logger.info("Harvest: {} new board(s) found, queued the {} deepest{}, left {} shallower unscored; skipped {} seed replay(s) and {} duplicate(s); {} waiting to be scored, {} dropped for lack of room; new thread records by depth: {}",
                        selection.picks().size(), chosen.size(),
                        chosen.isEmpty() ? "" : " (depth " + shallowest + ".." + deepest + ", beyond the first " + HARVEST_SAMPLE + " only boards at depth " + EXTRA_MIN_DEPTH + " or more)",
                        selection.picks().size() - chosen.size(),
                        selection.seedReplays(), selection.duplicates(), harvestScorer.pending(), dropped,
                        describeRecordDepths(selection.picks()));
            }
        } catch (Exception e) {
            logger.warn("Population harvest failed", e);
        }
    }

    /**
     * Feeds one launch's deep-board buffer to the intake and, when the score file asks for it, queues the
     * boards whose first 236 cells are new for scoring.
     */
    private static void handleDeepCapture(BlackwoodGpuEngine.DeepCapture deep, long nodesTaken) {
        if (deep == null) return;
        try {
            List<HarvestSelector.Pick> fresh = deepIntake.accept(deep.flat(), deep.captured(), deep.arrivals(),
                    deep.arrivalsByDepth(), nodesTaken);
            int scoreMin = deepIntake.scoreMinDepth(System.currentTimeMillis());
            if (scoreMin > 0) {
                for (HarvestSelector.Pick pick : fresh) {
                    if (pick.depth() >= scoreMin) harvestScorer.submit(pick.depth(), pick.board());
                }
            }
            String summary = deepIntake.summaryIfDue(DEEP_REPORT_LAUNCHES, DEEP_CAPTURE_MIN_DEPTH);
            if (summary != null) logger.info(summary);
        } catch (Exception e) {
            logger.warn("Deep-board intake failed", e);
        }
    }

    /** "250:170 251:12 ..." for the picks at depth 250 or more, so the harvest line can be set beside the deep-board counts. */
    private static String describeRecordDepths(List<HarvestSelector.Pick> picks) {
        int[] byDepth = new int[257];
        for (HarvestSelector.Pick pick : picks) byDepth[pick.depth()]++;
        StringBuilder sb = new StringBuilder();
        for (int d = 250; d <= 256; d++) {
            if (byDepth[d] > 0) sb.append(sb.length() == 0 ? "" : " ").append(d).append(':').append(byDepth[d]);
        }
        return sb.length() == 0 ? "none" : sb.toString();
    }

    /** Runs on the scoring thread. */
    private static void scoreHarvested(int depth, int[] board, BwPiece[] pieceByNumber,
                                       PieceInventory inventory, Path outputDir) {
        int conflicts = evaluateAndMaybeSave(board, depth, pieceByNumber, inventory, outputDir, false);
        if (conflicts < 0) return; // already logged as a failure
        reportedConflicts.add(conflicts);
        reportedShallowest = Math.min(reportedShallowest, depth);
        reportedDeepest = Math.max(reportedDeepest, depth);
        if (reportedConflicts.size() >= SCORING_REPORT_EVERY) {
            java.util.Collections.sort(reportedConflicts);
            int n = reportedConflicts.size();
            int atMost14 = 0;
            for (int c : reportedConflicts) if (c <= 14) atMost14++;
            logger.info("Harvest: scored {} board(s) at depth {}..{}, conflicts[best={} median={} worst={}, {} at 14 or fewer], {}, {}, {}, {} waiting",
                    n, reportedShallowest, reportedDeepest,
                    reportedConflicts.get(0), reportedConflicts.get(n / 2), reportedConflicts.get(n - 1), atMost14,
                    dk.puzzle.tools.TailOptimizer.stats(), dk.puzzle.tools.PairMovePolish.stats(), dk.puzzle.tools.PlateauLns.stats(),
                    harvestScorer.pending());
            reportedConflicts.clear();
            reportedShallowest = Integer.MAX_VALUE;
            reportedDeepest = 0;
        }
    }

    /** Cell-wise (pieceNumber,rotation) identity, for skipping boards already scored. */
    static String fingerprintOf(int[] board) {
        StringBuilder sb = new StringBuilder(1024);
        for (int i = 0; i < 256; i++) {
            if (board[i] == -1) { sb.append("..,"); continue; }
            BwRotatedPiece p = BwGpuTables.unpack(board[i]);
            sb.append(p.pieceNumber()).append(':').append(p.rotations()).append(',');
        }
        return sb.toString();
    }

    static void trySave(int[] board, int maxSolveIndex, BwPiece[] pieceByNumber,
                                PieceInventory inventory, Path outputDir) {
        evaluateAndMaybeSave(board, maxSolveIndex, pieceByNumber, inventory, outputDir, true);
    }

    /**
     * Synchronized because the scoring thread and the launch loop (a new depth record, see
     * trySave) both come through here, and the save/dedupe/prune bookkeeping below is not built for
     * two callers at once.
     *
     * @return the board's post-completion conflict count, whether or not it was saved, or -1 if
     *   scoring failed. Callers that only want the side effect (see trySave) can ignore it;
     *   scoreHarvested uses it to summarise the population's current quality.
     */
    private static synchronized int evaluateAndMaybeSave(int[] board, int maxSolveIndex, BwPiece[] pieceByNumber,
                                                         PieceInventory inventory, Path outputDir, boolean depthRecord) {
        try {
            BwRotatedPiece[] rotatedBoard = new BwRotatedPiece[256];
            for (int i = 0; i < 256; i++) {
                rotatedBoard[i] = (board[i] == -1) ? BwRotatedPiece.EMPTY : BwGpuTables.unpack(board[i]);
            }
            // buildBoardString's own trailing line is the bucas link -- reused as-is rather than
            // re-deriving it, so this goes through the exact same URL encoding trySave always has.
            String boardString = BwUtil.buildBoardString(rotatedBoard, pieceByNumber);
            String link = boardString.substring(boardString.lastIndexOf("https://"));

            // decodeBoardAuto translates Blackwood's raw 0-22 colour numbering (what the GPU board
            // and this link use) into HoleSolver's own packed representation -- required before any
            // of HoleSolver's board logic (PieceUtils.getNorth/East/South/West etc.) is meaningful.
            int[] decoded = HoleSolver.decodeBoardAuto(link, inventory, false);
            if (BlackwoodSolver.ROTATE_INSTANCE_DEGREES != 0) {
                // Un-rotate before repair, not after: this way applyCluePins()/CLUE_PINS -- which
                // only know the true official clue positions -- see all 5 clues at their real
                // cells and can protect them during the repair pass below, instead of needing to
                // be made rotation-aware themselves. See HoleSolver.unRotateForExport() javadoc.
                decoded = HoleSolver.unRotateForExport(decoded, BlackwoodSolver.ROTATE_INSTANCE_DEGREES);
            }
            HoleSolver.ConflictSolveResult result = HoleSolver.solveConflicts(decoded, inventory, false, SCORING_TRIALS,
                    BlackwoodSolver.ROTATE_INSTANCE_DEGREES);
            int[] completed = result.bestBoard();
            int conflicts = countConflicts(completed);
            // Checked directly against the board, independent of repair's own bookkeeping, so this
            // is ground truth on whether the rotated-search-plus-reconciliation pipeline is still
            // working -- not just an assumption carried forward from unRotateForExport(). "n/a" when
            // rotation is off, since applyCluePins() alone has always handled that case reliably.
            String fiveClueTag = fiveClueComplianceLogTag(completed, inventory);

            int bestOnDisk = bestConflictsOnDisk(outputDir);
            int keepThreshold = (bestOnDisk == Integer.MAX_VALUE)
                    ? Integer.MAX_VALUE : Math.max(alwaysSaveAtOrBelow(), bestOnDisk + 1);
            boolean exact = result.repairedBoard() == null;
            boolean budgetExhausted = result.anyRegionBudgetExhausted();
            // The real, playable link for the COMPLETED board -- distinct from the partial-board
            // `link` computed above, which still has holes and is only an intermediate value here.
            String completedLink = dk.puzzle.io.BucasExporter.exportBoard(completed);
            if (conflicts > keepThreshold) {
                if (depthRecord) {
                    logger.info("Depth record at {} pieces completed to {} conflicts -- not within 1 of best-on-disk ({}), not saving, exact={}, budgetExhausted={}, fiveClueCompliant={}: {}",
                            maxSolveIndex, conflicts, bestOnDisk, exact, budgetExhausted, fiveClueTag, completedLink);
                } else if (conflicts <= BOARD_LOG_MAX_CONFLICTS) {
                    logger.info("Harvested board at {} pieces completed to {} conflicts (best-on-disk {}), not saving, exact={}, budgetExhausted={}, fiveClueCompliant={}: {}",
                            maxSolveIndex, conflicts, bestOnDisk, exact, budgetExhausted, fiveClueTag, completedLink);
                }
                appendScoredBoardRow(maxSolveIndex, conflicts, depthRecord ? "depth-record" : "harvest", "rejected");
                return conflicts;
            }

            // Dedupe on the completed board, not the partial one it came from -- see
            // savedCompletedBoards for why a check on the partial board is not enough.
            String boardHash = sha256Hex(completedLink);
            if (savedCompletedBoards.contains(boardHash)) {
                logger.info("Completed board at {} conflicts already saved (possibly in an earlier run), skipping duplicate: {}",
                        conflicts, completedLink);
                appendScoredBoardRow(maxSolveIndex, conflicts, depthRecord ? "depth-record" : "harvest", "duplicate");
                return conflicts;
            }
            Files.createDirectories(outputDir);
            String timeId = LocalTime.now().format(DateTimeFormatter.ofPattern("HHmmss_SSS"));
            String prefix = "Errors" + conflicts + "_Base" + maxSolveIndex + "_" + timeId;
            HoleSolver.writePhysicalLayoutFile(outputDir.resolve(prefix + "_physical_layout.txt").toString(),
                    inventory, result.finalBoard(), result.repairedBoard());
            HoleSolver.writeRawBoardFile(outputDir.resolve(prefix + "_RawBoard.txt").toString(), inventory, completed);
            Files.writeString(outputDir.resolve(prefix + "_baseboard.txt"), boardString);
            // Remembered only once the files are on disk: a failed write must not leave the board marked as saved.
            savedCompletedBoards.add(boardHash);
            appendSavedBoardHash(outputDir, boardHash);
            logger.info("SAVED [{}]: {} pieces, {} conflicts -> {}, exact={}, budgetExhausted={}, fiveClueCompliant={}",
                    depthRecord ? "depth-record" : "harvest", maxSolveIndex, conflicts, prefix, exact, budgetExhausted, fiveClueTag);
            logger.info("COMPLETED_LINK {}_RawBoard.txt: {}", prefix, completedLink);
            appendCompletedLink(prefix, conflicts, maxSolveIndex, completedLink);
            DriveUploader.uploadRecord(prefix, conflicts, completedLink, "GPU");
            appendScoredBoardRow(maxSolveIndex, conflicts, depthRecord ? "depth-record" : "harvest", "saved");

            pruneAboveThreshold(outputDir, conflicts);
            return conflicts;
        } catch (Exception e) {
            logger.error("Failed to evaluate/save board at solveIndex={}", maxSolveIndex, e);
            return -1;
        }
    }

    /** Kept package-private for the harnesses; the runner itself only needs the two wrappers above. */
    static int harvestedCount() {
        return harvestSelector.seenCount();
    }

    /**
     * Appends one line to {@link #COMPLETED_LINKS_LOG}. Best-effort: a failure here must never
     * affect the save that already succeeded, matching this file's established pattern for every
     * other piece of ancillary bookkeeping (retention, dedup).
     */
    private static void appendCompletedLink(String prefix, int conflicts, int depth, String link) {
        try {
            Files.createDirectories(COMPLETED_LINKS_LOG.getParent());
            String timestamp = java.time.LocalDateTime.now()
                    .format(DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss"));
            String line = String.format("%s  conflicts=%-3d depth=%-3d  %s_RawBoard.txt  %s%n",
                    timestamp, conflicts, depth, prefix, link);
            Files.writeString(COMPLETED_LINKS_LOG, line, java.nio.charset.StandardCharsets.UTF_8,
                    java.nio.file.StandardOpenOption.CREATE, java.nio.file.StandardOpenOption.APPEND);
        } catch (IOException e) {
            logger.warn("Could not append to {}", COMPLETED_LINKS_LOG, e);
        }
    }

    /**
     * Appends one row per scored board to {@link #SCORED_BOARDS_LOG}, the only place the rejected
     * ones are all recorded. Best-effort, like every other piece of bookkeeping here.
     */
    private static void appendScoredBoardRow(int depth, int conflicts, String source, String outcome) {
        try {
            Files.createDirectories(SCORED_BOARDS_LOG.getParent());
            String header = Files.exists(SCORED_BOARDS_LOG) ? "" : "time\tdepth\tconflicts\tsource\toutcome" + System.lineSeparator();
            String timestamp = java.time.LocalDateTime.now()
                    .format(DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss"));
            String row = String.format("%s\t%d\t%d\t%s\t%s%n", timestamp, depth, conflicts, source, outcome);
            Files.writeString(SCORED_BOARDS_LOG, header + row, java.nio.charset.StandardCharsets.UTF_8,
                    java.nio.file.StandardOpenOption.CREATE, java.nio.file.StandardOpenOption.APPEND);
        } catch (IOException e) {
            logger.warn("Could not append to {}", SCORED_BOARDS_LOG, e);
        }
    }

    /**
     * Edge conflicts among ALL 256 cells of a fully hole-filled board (empty cells are not expected here): inner
     * mismatches plus frame edges that are not grey -- the same definition as TailOptimizer.countConflicts and the
     * physical-layout header. Counting only the inner edges let the hole-filling trade a frame violation for an inner
     * gain and still save the board under the lower label (78 of 998 saved GPU boards, for example
     * Errors13_Base252_034441_378, whose header says 15).
     */
    static int countConflicts(int[] board) {
        return BlackwoodSolver.countConflicts(board);
    }

    private static String fiveClueComplianceLogTag(int[] completed, PieceInventory inventory) {
        if (!BlackwoodSolver.NON_CENTER_HINTS_ENABLED) return "n/a";
        HoleSolver.FiveClueCompliance c = HoleSolver.checkFiveClueCompliance(completed, inventory);
        return c.isFullyCompliant() ? "5/5" : c.matchedCount() + "/5 (failed=" + c.failedPieces() + ")";
    }

    static int bestConflictsOnDisk(Path outputDir) {
        int best = Integer.MAX_VALUE;
        if (!Files.isDirectory(outputDir)) return best;
        try (DirectoryStream<Path> stream = Files.newDirectoryStream(outputDir, "Errors*_RawBoard.txt")) {
            for (Path p : stream) {
                Matcher m = LABELLED_NAME.matcher(p.getFileName().toString());
                if (m.matches()) best = Math.min(best, Integer.parseInt(m.group(1)));
            }
        } catch (IOException e) {
            logger.warn("Could not scan {} for best-on-disk conflicts", outputDir, e);
        }
        return best;
    }

    /**
     * Keeps only boards within 1 conflict of the best currently on disk, deleting the rest --
     * mirrors the policy already validated for the C# solver's output folder (same rationale: this
     * folder would otherwise accumulate every depth record ever reached, most of them superseded
     * within minutes). Recomputed from disk every time rather than tracked as running state, so a
     * later improvement retroactively cleans out now-stale near-misses too, not just future ones.
     */
    static void pruneAboveThreshold(Path outputDir, int justSavedConflicts) {
        try {
            Map<Path, Integer> conflictsByFile = new HashMap<>();
            try (DirectoryStream<Path> stream = Files.newDirectoryStream(outputDir, "Errors*_RawBoard.txt")) {
                for (Path p : stream) {
                    Matcher m = LABELLED_NAME.matcher(p.getFileName().toString());
                    if (m.matches()) conflictsByFile.put(p, Integer.parseInt(m.group(1)));
                }
            }
            if (conflictsByFile.isEmpty()) return;

            int minOnDisk = conflictsByFile.values().stream().mapToInt(Integer::intValue).min().orElse(0);
            int keepThreshold = Math.max(alwaysSaveAtOrBelow(), minOnDisk + 1);
            for (Map.Entry<Path, Integer> entry : conflictsByFile.entrySet()) {
                if (entry.getValue() <= keepThreshold) continue;
                Path rawBoardFile = entry.getKey();
                String name = rawBoardFile.getFileName().toString();
                String prefix = name.substring(0, name.length() - "_RawBoard.txt".length());
                Path layoutFile = rawBoardFile.resolveSibling(prefix + "_physical_layout.txt");
                // Third sibling (see evaluateAndMaybeSave) -- pruned together so a Blackwood-numbered
                // seed can't outlive the labelled pair that established its quality, same as the C#
                // solver's baseboard rename fixes the equivalent orphan problem there.
                Path baseboardFile = rawBoardFile.resolveSibling(prefix + "_baseboard.txt");
                Files.deleteIfExists(rawBoardFile);
                Files.deleteIfExists(layoutFile);
                Files.deleteIfExists(baseboardFile);
            }
        } catch (IOException e) {
            logger.warn("Retention cleanup failed in {}", outputDir, e);
        }
    }
}
