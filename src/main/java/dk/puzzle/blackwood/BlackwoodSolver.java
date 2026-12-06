package dk.puzzle.blackwood;

import dk.puzzle.core.PieceLoader;
import dk.puzzle.io.drive.DriveUploader;
import dk.puzzle.io.BucasExporter;
import dk.puzzle.model.PieceInventory;
import dk.puzzle.tools.HoleSolver;
import dk.puzzle.util.PieceUtils;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;

import java.io.IOException;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.Predicate;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

public class BlackwoodSolver {

    private static final Logger logger = LogManager.getLogger(BlackwoodSolver.class);

    static final long DEFAULT_NODE_CAP = parseLongEnv("ETERNITY_NODE_CAP", 50_000_000_000L); // matches C# `node_count > 50000000000`
    private static final int DEFAULT_SAVE_THRESHOLD = 239;
    private static final int ATTEMPTS_PER_WORKER_PER_BATCH = 5;
    private static final int SCORING_TRIALS = 5000;

    static boolean NON_CENTER_HINTS_ENABLED =
            "true".equalsIgnoreCase(System.getenv("ETERNITY_NON_CENTER_HINTS"));

    private record HintPin(int pieceNumber, int row, int col, int rotation) {
    }

    private static final List<HintPin> BASE_HINT_PINS = List.of(
            new HintPin(139, 7, 7, 2),   // center, 270 deg -- the one pin that was always correct
            new HintPin(181, 2, 2, 3),   // 0 deg
            new HintPin(249, 2, 13, 0),  // 90 deg
            new HintPin(208, 13, 2, 3),  // 0 deg
            new HintPin(255, 13, 13, 3));// 0 deg

    /**
     * Eighteen (piece, cell, rotation) placements proven impossible under the strict-five-clue
     * regime by exhaustive SAT/DRAT certificate: Horvath, "Eighteen Certified Impossible
     * Placements in Eternity II with the Five Official Clues Fixed",
     * github.com/blackencino/eternity-ii-negative-facts, field/certificates/manifest.json.
     * Fields are given exactly as published there: pieceNumber is 1-256, x/yFromTop are 0-based
     * board coordinates from the left/top, orientation is the paper's own 0-3 CCW-from-reference
     * convention (their field/e2_candidate_cnf.py, oriented_edges()).
     * <p>
     */
    private record NegativeFact(int pieceNumber, int x, int yFromTop, int orientation) {
        /** masterPieceLookup's row runs bottom-up (row 15 = top row, see the loop in prepare()). */
        int masterPieceLookupIndex() {
            return (15 - yFromTop) * 16 + x;
        }

        /** Our BwRotatedPiece.rotations() scale is the paper's orientation, negated mod 4. */
        int requiredRotation() {
            return (4 - orientation) % 4;
        }
    }

    private static final List<NegativeFact> NEGATIVE_FACTS = List.of(
            new NegativeFact(122, 1, 14, 1),
            new NegativeFact(149, 3, 14, 1),
            new NegativeFact(212, 3, 14, 0),
            new NegativeFact(124, 14, 14, 2),
            new NegativeFact(149, 14, 12, 2),
            new NegativeFact(212, 14, 12, 1),
            new NegativeFact(124, 14, 3, 3),
            new NegativeFact(131, 3, 1, 1),
            new NegativeFact(161, 3, 1, 1),
            new NegativeFact(177, 3, 1, 3),
            new NegativeFact(192, 3, 1, 1),
            new NegativeFact(244, 3, 1, 0),
            new NegativeFact(250, 3, 1, 3),
            new NegativeFact(112, 12, 1, 0),
            new NegativeFact(198, 12, 1, 3),
            new NegativeFact(236, 12, 1, 1),
            new NegativeFact(131, 14, 1, 1),
            new NegativeFact(161, 14, 1, 1));

    static int ROTATE_INSTANCE_DEGREES = parseRotateInstanceEnv();

    private static int parseRotateInstanceEnv() {
        String v = System.getenv("ETERNITY_ROTATE_INSTANCE");
        if (v == null || v.isBlank()) return 0;
        int degrees = Integer.parseInt(v.trim());
        if (degrees != 0 && degrees != 90 && degrees != 180 && degrees != 270) {
            throw new IllegalArgumentException("ETERNITY_ROTATE_INSTANCE must be 0, 90, 180, or 270, got: " + v);
        }
        return degrees;
    }

    /** BASE_HINT_PINS with the 4 non-center hints rotated by ROTATE_INSTANCE_DEGREES; center (139) never moves. */
    private static List<HintPin> activeHintPins() {
        if (ROTATE_INSTANCE_DEGREES == 0) return BASE_HINT_PINS;
        return BASE_HINT_PINS.stream().map(h -> {
            if (h.pieceNumber() == 139) return h;
            // HintPin stores blackwood-internal (bottom-up) row; the verified rotation formula
            // operates in top-down (bucas/physical_layout) convention -- convert out and back.
            int topRow = 15 - h.row();
            int r = topRow, c = h.col();
            int turns = (ROTATE_INSTANCE_DEGREES / 90) % 4;
            for (int i = 0; i < turns; i++) {
                int nr = c, nc = 15 - r;
                r = nr; c = nc;
            }
            int newBlackwoodRow = 15 - r;
            // Blackwood-internal rotation-index <-> degrees relation, verified against
            // BASE_HINT_PINS's own 181/208/249/255 entries (index 2 -> 270 deg, index 3 -> 0 deg).
            int oldDegrees = ((h.rotation() + 1) % 4) * 90;
            int newDegrees = (oldDegrees + ROTATE_INSTANCE_DEGREES) % 360;
            int newRotation = (((newDegrees / 90) - 1) + 4) % 4;
            return new HintPin(h.pieceNumber(), newBlackwoodRow, c, newRotation);
        }).toList();
    }
    private static final Pattern LABELLED_NAME = Pattern.compile("^Errors(\\d+)_Base(\\d+)_.*_RawBoard\\.txt$");
    private static final Path COMPLETED_LINKS_LOG = Path.of("logs", "java_port_completed_links.log");

    private final int saveThreshold;
    private final Path outputDir;
    private final int numWorkers;
    private final String piecesFilePath;

    private List<BwPiece> boardPieces;
    private BwPiece[] pieceByNumber; // index = pieceNumber, length 257
    private PieceInventory inventory; // HoleSolver's own representation, built once alongside boardPieces
    // Concurrent: evaluateAndMaybeSave can be called from any of numWorkers worker threads at once.
    private final Set<String> savedCompletedBoards = ConcurrentHashMap.newKeySet();

    BwRotatedPiece[][] corners;
    BwRotatedPiece[][] leftSides;
    BwRotatedPiece[][] topSides;
    BwRotatedPiece[][] rightSidesWithBreaks;
    BwRotatedPiece[][] rightSidesWithoutBreaks;
    BwRotatedPiece[][] middlesWithBreak;
    BwRotatedPiece[][] middlesNoBreak;
    BwRotatedPiece[][] southStart;
    BwRotatedPiece[][] westStart;
    BwRotatedPiece[][] start; // piece 139, the center clue
    // The 4 non-center clues. Named individually, not held in a Map, because BwGpuTables.build()
    // matches masterPieceLookup entries against tablesInOrder() by REFERENCE IDENTITY -- each one
    // needs its own distinct, directly-nameable field for that to work.
    BwRotatedPiece[][] hint208;
    BwRotatedPiece[][] hint255;
    BwRotatedPiece[][] hint181;
    BwRotatedPiece[][] hint249;
    Map<Integer, List<BwUtil.RotatedCandidate>> bottomSidePiecesRotated; // raw, re-sorted every attempt
    BwRotatedPiece[][][] masterPieceLookup;
    int[] boardOrderRow;
    int[] boardOrderCol;
    int[] breakArray;
    int[] heuristicArray;

    // Verification instrumentation -- see plan's "solve_index==0 edge case" note.
    private final AtomicLong exhaustedAtSeedCount = new AtomicLong();

    public BlackwoodSolver() {
        this(DEFAULT_SAVE_THRESHOLD, defaultOutputDir(), defaultWorkerCount(), "src/main/resources/JBlackwood_Pieces.txt");
    }

    public BlackwoodSolver(int saveThreshold, Path outputDir, int numWorkers, String piecesFilePath) {
        this.saveThreshold = saveThreshold;
        this.outputDir = outputDir;
        this.numWorkers = numWorkers;
        this.piecesFilePath = piecesFilePath;
    }

    private static Path defaultOutputDir() {
        return Path.of(System.getProperty("user.home"), "EternitySolutions_JavaCPU");
    }

    private static int defaultWorkerCount() {
        return Math.max(1, Runtime.getRuntime().availableProcessors() - 1);
    }

    long exhaustedAtSeedCount() {
        return exhaustedAtSeedCount.get();
    }

    /** Mirrors Prepare_Pieces_And_Heuristics(). Single-threaded; call before launching a batch of workers. */
    void prepare() throws Exception {
        if (boardPieces == null) {
            boardPieces = BwUtil.getPieces(piecesFilePath);
            pieceByNumber = new BwPiece[257];
            for (BwPiece p : boardPieces) {
                pieceByNumber[p.pieceNumber()] = p;
            }
            // HoleSolver's own representation, needed by evaluateAndMaybeSave's completion pass --
            // separate from Blackwood's raw numbering above, built once since it never changes.
            inventory = new PieceInventory(PieceLoader.loadPieces());
        }

        List<BwPiece> cornerPieces = boardPieces.stream().filter(p -> p.pieceType() == 2).toList();
        List<BwPiece> sidePieces = boardPieces.stream().filter(p -> p.pieceType() == 1).toList();
        List<HintPin> hintPins = activeHintPins();
        Map<Integer, HintPin> pinByPiece = hintPins.stream()
                .collect(java.util.stream.Collectors.toMap(HintPin::pieceNumber, h -> h));
        HintPin startPin = pinByPiece.get(139);
        HintPin pin181 = pinByPiece.get(181);
        HintPin pin249 = pinByPiece.get(249);
        HintPin pin208 = pinByPiece.get(208);
        HintPin pin255 = pinByPiece.get(255);
        // Center (139) is excluded from the general pool unconditionally, matching main/master's
        // pre-existing behaviour. The other 4 are only pulled out when the switch is on --
        // otherwise they must stay available to the general search like any other middle piece.
        Set<Integer> hintPieceNumbers = NON_CENTER_HINTS_ENABLED
                ? pinByPiece.keySet()
                : Set.of(139);
        List<BwPiece> middlePieces = boardPieces.stream().filter(p -> p.pieceType() == 0 && !hintPieceNumbers.contains(p.pieceNumber())).toList();
        java.util.function.Function<Integer, BwPiece> hintPiece = num ->
                boardPieces.stream().filter(p -> p.pieceNumber() == num).findFirst()
                        .orElseThrow(() -> new IllegalStateException("Hint piece " + num + " not found in piece set"));

        // Mints an INDEPENDENT Random per table below (see freshTableRandom) instead of every table
        // drawing from one shared sequential stream. Ported from Eternity2_CPU's double-breaks
        // branch: DOUBLE_BREAK_ENABLED widens topSides/rightSidesWithBreaks/middlesWithBreak (more
        // candidates pass addCandidateIfValid), which shifts how many rand draws THOSE tables
        // consume -- with one shared stream, that desynced the tie-break jitter of every table built
        // afterward too, including middlesNoBreak. Still a fresh, unseeded realization every
        // prepare() call overall, matching C#'s lifetime -- only the cross-table coupling is removed.
        Random rand = new Random();

        corners = buildTable(cornerPieces, false, null, freshTableRandom(rand));

        List<BwUtil.RotatedCandidate> sidesNoBreak = new ArrayList<>();
        for (BwPiece p : sidePieces) {
            sidesNoBreak.addAll(BwUtil.getRotatedPieces(p, false));
        }
        List<BwUtil.RotatedCandidate> sidesWithBreak = new ArrayList<>();
        for (BwPiece p : sidePieces) {
            sidesWithBreak.addAll(BwUtil.getRotatedPieces(p, true));
        }

        bottomSidePiecesRotated = BwUtil.groupByLeftBottom(filterRotation(sidesNoBreak, 0)); // raw, unsorted
        leftSides = BwUtil.sortAndFreezeByScore(BwUtil.groupByLeftBottom(filterRotation(sidesNoBreak, 1)), freshTableRandom(rand));
        rightSidesWithoutBreaks = BwUtil.sortAndFreezeByScore(BwUtil.groupByLeftBottom(filterRotation(sidesNoBreak, 3)), freshTableRandom(rand));
        topSides = BwUtil.sortAndFreezeByScore(BwUtil.groupByLeftBottom(filterRotation(sidesWithBreak, 2)), freshTableRandom(rand));
        rightSidesWithBreaks = BwUtil.sortAndFreezeByScore(BwUtil.groupByLeftBottom(filterRotation(sidesWithBreak, 3)), freshTableRandom(rand));

        middlesWithBreak = buildTable(middlePieces, true, null, freshTableRandom(rand));
        middlesNoBreak = buildTable(middlePieces, false, null, freshTableRandom(rand));
        southStart = buildTable(middlePieces, false, rp -> rp.topSide() == 6, freshTableRandom(rand));
        westStart = buildTable(middlePieces, false, rp -> rp.rightSide() == 11, freshTableRandom(rand));
        start = buildTable(List.of(hintPiece.apply(139)), false, rp -> rp.rotations() == startPin.rotation(), freshTableRandom(rand));
        hint208 = buildTable(List.of(hintPiece.apply(208)), true, rp -> rp.rotations() == pin208.rotation(), freshTableRandom(rand));
        hint255 = buildTable(List.of(hintPiece.apply(255)), true, rp -> rp.rotations() == pin255.rotation(), freshTableRandom(rand));
        hint181 = buildTable(List.of(hintPiece.apply(181)), true, rp -> rp.rotations() == pin181.rotation(), freshTableRandom(rand));
        hint249 = buildTable(List.of(hintPiece.apply(249)), true, rp -> rp.rotations() == pin249.rotation(), freshTableRandom(rand));

        if (corners[0] == null || corners[0].length == 0) {
            throw new IllegalStateException("corners[0] is empty -- no corner piece qualifies for LeftBottom=0; step-0 seeding would fail.");
        }

        BwUtil.BoardOrder order = BwUtil.getBoardOrder();
        boardOrderRow = order.rows();
        boardOrderCol = order.cols();
        breakArray = BwUtil.getBreakArray(NON_CENTER_HINTS_ENABLED);
        heuristicArray = BwUtil.getHeuristicArray();

        int firstBreakIndex = BwUtil.firstBreakIndex();
        masterPieceLookup = new BwRotatedPiece[256][][];
        for (int i = 0; i < 256; i++) {
            int row = boardOrderRow[i];
            int col = boardOrderCol[i];
            if (row == 15) {
                masterPieceLookup[row * 16 + col] = (col == 15 || col == 0) ? corners : topSides;
            } else if (row == 0) {
                // Deliberately left null -- row 0 handled specially in solvePuzzle() via bottomSides/corners.
            } else if (col == 15) {
                masterPieceLookup[row * 16 + col] = (i < firstBreakIndex) ? rightSidesWithoutBreaks : rightSidesWithBreaks;
            } else if (col == 0) {
                masterPieceLookup[row * 16 + col] = leftSides;
            } else if (row == startPin.row() && col == startPin.col()) {
                masterPieceLookup[row * 16 + col] = start;
            } else if (NON_CENTER_HINTS_ENABLED && row == pin181.row() && col == pin181.col()) {
                masterPieceLookup[row * 16 + col] = hint181;
            } else if (NON_CENTER_HINTS_ENABLED && row == pin249.row() && col == pin249.col()) {
                masterPieceLookup[row * 16 + col] = hint249;
            } else if (NON_CENTER_HINTS_ENABLED && row == pin208.row() && col == pin208.col()) {
                masterPieceLookup[row * 16 + col] = hint208;
            } else if (NON_CENTER_HINTS_ENABLED && row == pin255.row() && col == pin255.col()) {
                masterPieceLookup[row * 16 + col] = hint255;
            } else if (row == 7 && col == 6) {
                masterPieceLookup[row * 16 + col] = westStart;
            } else if (row == 6 && col == 7) {
                masterPieceLookup[row * 16 + col] = southStart;
            } else {
                masterPieceLookup[row * 16 + col] = (i < firstBreakIndex) ? middlesNoBreak : middlesWithBreak;
            }
        }
        // applyNegativeFacts() is deliberately NOT called here -- BwGpuTables.build() (the GPU
        // runner's only consumer of masterPieceLookup) requires every entry to be
        // REFERENCE-IDENTICAL to one of the 14 fixed table objects (NUM_TABLES=14, mirrored in
        // SolveBlackwoodKernel.cu). Cloning a filtered table for these 8 cells breaks that
        // identity and throws on the runner's next restart. Needs new GPU table slots (kernel +
        // .ptx change) to wire in for real.
    }

    /**
     * Removes the 18 NEGATIVE_FACTS placements from their specific cells only. Several
     * masterPieceLookup entries above are shared BY REFERENCE (middlesNoBreak, middlesWithBreak,
     * etc.) across many cells, so each affected cell gets its own filtered clone here rather than
     * mutating a shared table -- otherwise a fact proven for one cell would wrongly also strip
     * that (piece, rotation) from every other cell reusing the same table object.
     *
     * <p>Not yet called from {@link #prepare()} -- see the comment there. Package-private (not
     * private) so BlackwoodSolverNegativeFactsTest can call it explicitly post-prepare(); kept
     * here, compiled and covered, so the verified cell/rotation conversions don't need to be
     * redone once there's a real place to wire it in (this class's own solvePuzzle(), or after
     * BwGpuTables grows a 15th+ table slot).
     */
    void applyNegativeFacts() {
        if (!(NON_CENTER_HINTS_ENABLED && ROTATE_INSTANCE_DEGREES == 0)) {
            return; // the proof assumes all five clues fixed at their official position/rotation
        }
        Map<Integer, List<NegativeFact>> factsByCell = new HashMap<>();
        for (NegativeFact fact : NEGATIVE_FACTS) {
            factsByCell.computeIfAbsent(fact.masterPieceLookupIndex(), k -> new ArrayList<>()).add(fact);
        }
        for (Map.Entry<Integer, List<NegativeFact>> entry : factsByCell.entrySet()) {
            int mplIndex = entry.getKey();
            List<NegativeFact> excluded = entry.getValue();
            BwRotatedPiece[][] original = masterPieceLookup[mplIndex];
            if (original == null) {
                continue;
            }
            BwRotatedPiece[][] filtered = new BwRotatedPiece[original.length][];
            for (int bucket = 0; bucket < original.length; bucket++) {
                BwRotatedPiece[] candidates = original[bucket];
                filtered[bucket] = candidates == null ? null : Arrays.stream(candidates)
                        .filter(c -> excluded.stream().noneMatch(
                                f -> f.pieceNumber() == c.pieceNumber() && f.requiredRotation() == c.rotations()))
                        .toArray(BwRotatedPiece[]::new);
            }
            masterPieceLookup[mplIndex] = filtered;
        }
    }

    /**
     * Mints an independently-seeded Random for one table's own tie-break jitter, drawing exactly
     * one long from the shared per-batch seed source regardless of how many candidates that table
     * ends up with -- see prepare()'s own comment on why this matters.
     */
    private static Random freshTableRandom(Random seedSource) {
        return new Random(seedSource.nextLong());
    }

    private BwRotatedPiece[][] buildTable(List<BwPiece> pieces, boolean allowBreaks, Predicate<BwRotatedPiece> filter, Random rand) {
        List<BwUtil.RotatedCandidate> all = new ArrayList<>();
        for (BwPiece piece : pieces) {
            all.addAll(BwUtil.getRotatedPieces(piece, allowBreaks));
        }
        if (filter != null) {
            all = all.stream().filter(c -> filter.test(c.rotatedPiece())).toList();
        }
        return BwUtil.sortAndFreezeByScore(BwUtil.groupByLeftBottom(all), rand);
    }

    private static List<BwUtil.RotatedCandidate> filterRotation(List<BwUtil.RotatedCandidate> list, int rotation) {
        return list.stream().filter(c -> c.rotatedPiece().rotations() == rotation).toList();
    }

    public record SolveResult(int maxSolveIndex, BwRotatedPiece[] board, long nodeCount, boolean completed,
                              long lastImprovementNode, long maxLateGap) {
    }

    /** Depth past which an improvement counts as "late" for {@link SolveResult#maxLateGap}. */
    static final int LATE_DEPTH = 240;

    /** Java-only guard: the general row==0,col==0 path would otherwise read board[-1] (see plan's edge-case note). */
    static boolean attemptExhausted(int solveIndex) {
        return solveIndex < 1;
    }

    SolveResult solvePuzzle() {
        return solvePuzzle(DEFAULT_NODE_CAP);
    }

    /** Mirrors SolvePuzzle(). nodeCap is injectable for bounded tests; production uses DEFAULT_NODE_CAP. */
    SolveResult solvePuzzle(long nodeCap) {
        boolean[] pieceUsed = new boolean[257];
        int[] cumulativeHeuristicSideCount = new int[256];
        int[] pieceIndexToTryNext = new int[256];
        int[] cumulativeBreaks = new int[256];
        BwRotatedPiece[] board = new BwRotatedPiece[256];
        Arrays.fill(board, BwRotatedPiece.EMPTY);

        Random rand = new Random(); // fresh per attempt

        BwRotatedPiece[][] bottomSides = BwUtil.sortAndFreezeBottomSides(bottomSidePiecesRotated, rand);

        BwRotatedPiece[] cornerZero = corners[0];
        board[0] = cornerZero[rand.nextInt(cornerZero.length)]; // uniform pick -- see plan text for why this is faithful
        pieceUsed[board[0].pieceNumber()] = true;
        cumulativeBreaks[0] = 0;
        cumulativeHeuristicSideCount[0] = board[0].heuristicSideCount();

        int solveIndex = 1;
        int maxSolveIndex = solveIndex;
        long nodeCount = 0;
        long lastImprovementNode = 0;
        long maxLateGap = 0;

        while (true) {
            nodeCount++;

            if (solveIndex > maxSolveIndex) {
                // Measure the quiet spell BEFORE overwriting lastImprovementNode. Only gains that
                // land deep count: the early climb to ~240 is near-instant and its sub-second gaps
                // would drown out the late-stage dry spells that actually set the threshold.
                if (solveIndex >= LATE_DEPTH) {
                    long gap = nodeCount - lastImprovementNode;
                    if (gap > maxLateGap) maxLateGap = gap;
                }
                maxSolveIndex = solveIndex;
                lastImprovementNode = nodeCount;
                if (maxSolveIndex >= saveThreshold) {
                    evaluateAndMaybeSave(board, maxSolveIndex);
                    if (maxSolveIndex >= 256) {
                        return new SolveResult(maxSolveIndex, board, nodeCount, true, lastImprovementNode, maxLateGap);
                    }
                }
            }

            if (nodeCount > nodeCap) {
                return new SolveResult(maxSolveIndex, board, nodeCount, false, lastImprovementNode, maxLateGap);
            }

            if (attemptExhausted(solveIndex)) {
                exhaustedAtSeedCount.incrementAndGet();
                return new SolveResult(maxSolveIndex, board, nodeCount, false, lastImprovementNode, maxLateGap);
            }

            int row = boardOrderRow[solveIndex];
            int col = boardOrderCol[solveIndex];

            if (board[row * 16 + col].pieceNumber() > 0) {
                pieceUsed[board[row * 16 + col].pieceNumber()] = false;
                board[row * 16 + col] = BwRotatedPiece.EMPTY;
            }

            BwRotatedPiece[] candidates;
            if (row == 0) {
                candidates = (col < 15)
                        ? bottomSides[board[row * 16 + (col - 1)].rightSide() * 23]
                        : corners[board[row * 16 + (col - 1)].rightSide() * 23];
            } else {
                int leftSide = (col == 0) ? 0 : board[row * 16 + (col - 1)].rightSide();
                candidates = masterPieceLookup[row * 16 + col][leftSide * 23 + board[(row - 1) * 16 + col].topSide()];
            }

            boolean foundPiece = false;
            if (candidates != null) {
                int breaksThisTurn = breakArray[solveIndex] - cumulativeBreaks[solveIndex - 1];
                // A candidate needing 2 simultaneous breaks is only meant to be reachable at
                // BwUtil.DOUBLE_BREAK_STEP -- see BwUtil for the full rationale and the CPU repo's
                // measurement of what happens without this scoping. No-op when DOUBLE_BREAK_ENABLED
                // is off, since no table ever contains breakCount==2 entries in that case.
                int effectiveBreakCap = (BwUtil.DOUBLE_BREAK_ENABLED && solveIndex == BwUtil.DOUBLE_BREAK_STEP)
                        ? breaksThisTurn : Math.min(breaksThisTurn, 1);
                int tryIndex = pieceIndexToTryNext[solveIndex];

                for (int i = tryIndex; i < candidates.length; i++) {
                    if (candidates[i].breakCount() > effectiveBreakCap) {
                        break;
                    }

                    if (!pieceUsed[candidates[i].pieceNumber()]) {
                        if (solveIndex <= BwUtil.MAX_HEURISTIC_INDEX) {
                            if ((cumulativeHeuristicSideCount[solveIndex - 1] + candidates[i].heuristicSideCount())
                                    < heuristicArray[solveIndex]) {
                                break; // abandons the WHOLE scan for this solveIndex, not just this candidate
                            }
                        }

                        foundPiece = true;
                        BwRotatedPiece piece = candidates[i];
                        board[row * 16 + col] = piece;
                        pieceUsed[piece.pieceNumber()] = true;
                        cumulativeBreaks[solveIndex] = cumulativeBreaks[solveIndex - 1] + piece.breakCount();
                        cumulativeHeuristicSideCount[solveIndex] = cumulativeHeuristicSideCount[solveIndex - 1] + piece.heuristicSideCount();
                        pieceIndexToTryNext[solveIndex] = i + 1;
                        solveIndex++;
                        break;
                    }
                }
            }

            if (!foundPiece) {
                pieceIndexToTryNext[solveIndex] = 0;
                solveIndex--;
            }
        }
    }

    private void evaluateAndMaybeSave(BwRotatedPiece[] board, int maxSolveIndex) {
        try {
            String boardString = BwUtil.buildBoardString(board, pieceByNumber);
            String link = boardString.substring(boardString.lastIndexOf("https://"));

            int[] decoded = HoleSolver.decodeBoardAuto(link, inventory, false);
            if (ROTATE_INSTANCE_DEGREES != 0) {
                decoded = HoleSolver.unRotateForExport(decoded, ROTATE_INSTANCE_DEGREES);
            }
            HoleSolver.ConflictSolveResult result = HoleSolver.solveConflicts(decoded, inventory, false, SCORING_TRIALS,
                    ROTATE_INSTANCE_DEGREES);
            int[] completed = result.bestBoard();
            int conflicts = countConflicts(completed);
            String fiveClueTag = fiveClueComplianceLogTag(completed);

            boolean exact = result.repairedBoard() == null;
            boolean budgetExhausted = result.anyRegionBudgetExhausted();
            int bestOnDisk = bestConflictsOnDisk(outputDir);
            int keepThreshold = (bestOnDisk == Integer.MAX_VALUE)
                    ? Integer.MAX_VALUE : Math.max(alwaysSaveAtOrBelow(), bestOnDisk + 1);
            if (conflicts > keepThreshold) {
                logger.info("Depth record at {} pieces completed to {} conflicts -- not within 1 of best-on-disk ({}), not saving, exact={}, budgetExhausted={}, fiveClueCompliant={}",
                        maxSolveIndex, conflicts, bestOnDisk, exact, budgetExhausted, fiveClueTag);
                return;
            }

            String completedLink = BucasExporter.exportBoard(completed);
            if (!savedCompletedBoards.add(completedLink)) {
                logger.debug("Completed board at {} conflicts already saved, skipping duplicate", conflicts);
                return;
            }

            Files.createDirectories(outputDir);
            String timeId = LocalTime.now().format(DateTimeFormatter.ofPattern("HHmmss_SSS"));
            String prefix = "Errors" + conflicts + "_Base" + maxSolveIndex + "_" + timeId;
            HoleSolver.writePhysicalLayoutFile(outputDir.resolve(prefix + "_physical_layout.txt").toString(),
                    inventory, result.finalBoard(), result.repairedBoard());
            HoleSolver.writeRawBoardFile(outputDir.resolve(prefix + "_RawBoard.txt").toString(), inventory, completed);
            Files.writeString(outputDir.resolve(prefix + "_baseboard.txt"), boardString);
            logger.info("Saved new personal best [depth-record]: {} pieces, {} conflicts -> {}, exact={}, budgetExhausted={}, fiveClueCompliant={}", maxSolveIndex, conflicts, prefix, exact, budgetExhausted, fiveClueTag);
            appendCompletedLink(prefix, conflicts, maxSolveIndex, completedLink);
            DriveUploader.uploadRecord(prefix, conflicts, completedLink, "Java-CPU");

            pruneAboveThreshold(outputDir, conflicts);
        } catch (Exception e) {
            logger.error("Failed to evaluate/save board at solveIndex={}", maxSolveIndex, e);
        }
    }

    /**
     * Appends one line to {@link #COMPLETED_LINKS_LOG}. Best-effort: a failure here must never
     * affect the save that already succeeded. Direct file write, not a log4j appender -- same
     * reasoning as the GPU runner's own appendCompletedLink.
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

    // See BlackwoodGpuRunner's alwaysSaveAtOrBelow() for the full rationale: the save/retention
    // window is normally "within 1 of best-on-disk", which tightens forever as the record improves.
    // This floor keeps results at or below it permanently save-worthy regardless. Mirror any change
    // in BlackwoodGpuRunner.java, the CPU repo's copy of this file, and Util.cs's PruneAboveThreshold.
    // 2026-10-20: 12 -> 13 without hints, see BlackwoodGpuRunner's alwaysSaveAtOrBelow().
    private static int alwaysSaveAtOrBelow() {
        return parseIntEnv("ETERNITY_SAVE_FLOOR", NON_CENTER_HINTS_ENABLED ? 18 : 13);
    }

    /** "5/5", "N/5 (failed=[...])", or "n/a" when hints are off -- see BlackwoodGpuRunner's copy for why this is not gated on rotation. */
    private String fiveClueComplianceLogTag(int[] completed) {
        if (!NON_CENTER_HINTS_ENABLED) return "n/a";
        HoleSolver.FiveClueCompliance c = HoleSolver.checkFiveClueCompliance(completed, inventory);
        return c.isFullyCompliant() ? "5/5" : c.matchedCount() + "/5 (failed=" + c.failedPieces() + ")";
    }

    /**
     * Edge conflicts among all 256 cells of a hole-filled board: inner mismatches plus frame edges that are not
     * grey. The single definition every caller shares; counting only the inner edges let
     * hole-filling trade a frame violation for an inner gain and still be saved under the lower label.
     */
    static int countConflicts(int[] board) {
        int conflicts = 0;
        for (int r = 0; r < 16; r++) {
            for (int c = 0; c < 16; c++) {
                int i = r * 16 + c;
                if (c < 15 && PieceUtils.getEast(board[i]) != PieceUtils.getWest(board[i + 1])) conflicts++;
                if (r < 15 && PieceUtils.getSouth(board[i]) != PieceUtils.getNorth(board[i + 16])) conflicts++;
                if (r == 0 && PieceUtils.getNorth(board[i]) != PieceUtils.BORDER_COLOR) conflicts++;
                if (r == 15 && PieceUtils.getSouth(board[i]) != PieceUtils.BORDER_COLOR) conflicts++;
                if (c == 0 && PieceUtils.getWest(board[i]) != PieceUtils.BORDER_COLOR) conflicts++;
                if (c == 15 && PieceUtils.getEast(board[i]) != PieceUtils.BORDER_COLOR) conflicts++;
            }
        }
        return conflicts;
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

    /** Keeps only boards within 1 conflict of the best currently on disk -- mirrors the GPU runner's own policy. */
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
                Path baseboardFile = rawBoardFile.resolveSibling(prefix + "_baseboard.txt");
                Files.deleteIfExists(rawBoardFile);
                Files.deleteIfExists(layoutFile);
                Files.deleteIfExists(baseboardFile);
            }
        } catch (IOException e) {
            logger.warn("Retention cleanup failed in {}", outputDir, e);
        }
    }

    /** Mirrors Main()'s outer while(true) + Parallel.For. */
    public void run() {
        while (true) {
            try {
                prepare();
            } catch (Exception e) {
                logger.error("prepare() failed", e);
                return;
            }
            logger.info("Tables rebuilt; {} attempts queued across {} workers. breakIndexesAllowed={}",
                    numWorkers * ATTEMPTS_PER_WORKER_PER_BATCH, numWorkers,
                    Arrays.toString(BwUtil.BREAK_INDEXES_ALLOWED));

            int attemptsThisBatch = numWorkers * ATTEMPTS_PER_WORKER_PER_BATCH;
            ExecutorService executor = Executors.newFixedThreadPool(numWorkers);
            List<Future<?>> futures = new ArrayList<>();
            for (int i = 0; i < attemptsThisBatch; i++) {
                futures.add(executor.submit(() -> {
                    SolveResult r = solvePuzzle();
                    logger.info("Attempt done: maxSolveIndex={} nodeCount={} completed={} lastImprovementNode={} stagnationNodes={} maxLateGap={}",
                            r.maxSolveIndex(), r.nodeCount(), r.completed(),
                            r.lastImprovementNode(), r.nodeCount() - r.lastImprovementNode(), r.maxLateGap());
                }));
            }
            for (Future<?> f : futures) {
                try {
                    f.get();
                } catch (Exception e) {
                    logger.error("Attempt failed", e);
                }
            }
            executor.shutdown();
            logger.info("Batch complete ({} attempts). exhaustedAtSeedCount so far = {}",
                    attemptsThisBatch, exhaustedAtSeedCount());
        }
    }

    public static void main(String[] args) {
        new BlackwoodSolver().run();
    }
}
