package dk.puzzle.blackwood;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.FileTime;
import java.time.Instant;
import java.time.LocalDateTime;
import java.time.ZoneId;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;

/**
 * The runner resumes its high score from the deepest save in the save folder. Saves from the double-break time sit deeper than a
 * single-break search reaches (a 256 from Oct 22 against a single-break ceiling of 252), so a single-break run counts only the saves
 * written since the switch; a double-break run, and a run with ETERNITY_GPU_HIGHSCORE_SINCE=none, count them all.
 */
class BlackwoodGpuRunnerHighScoreTest {

    private static final Instant SWITCH = at("2026-10-25T22:57:31");
    private static final Instant DOUBLE_BREAK_ERA = at("2026-10-22T17:43:51");
    private static final Instant SINGLE_BREAK_ERA = at("2026-11-08T12:42:39");

    private static Instant at(String localDateTime) {
        return LocalDateTime.parse(localDateTime).atZone(ZoneId.systemDefault()).toInstant();
    }

    private static Path save(Path dir, String name, Instant writtenAt) throws IOException {
        Path p = Files.writeString(dir.resolve(name), "x");
        Files.setLastModifiedTime(p, FileTime.from(writtenAt));
        return p;
    }

    private static void doubleAndSingleBreakSaves(Path dir) throws IOException {
        save(dir, "Errors11_Base256_174351_280_RawBoard.txt", DOUBLE_BREAK_ERA);
        save(dir, "Errors13_Base252_124239_757_RawBoard.txt", SINGLE_BREAK_ERA);
    }

    @Test
    void withoutACutoffEverySaveCounts(@TempDir Path dir) throws IOException {
        doubleAndSingleBreakSaves(dir);
        assertEquals(256, BlackwoodGpuRunner.scanExistingHighScore(dir, null));
    }

    @Test
    void savesFromBeforeTheCutoffAreIgnored(@TempDir Path dir) throws IOException {
        doubleAndSingleBreakSaves(dir);
        assertEquals(252, BlackwoodGpuRunner.scanExistingHighScore(dir, SWITCH));
    }

    @Test
    void aCutoffAfterEverySaveGivesZero(@TempDir Path dir) throws IOException {
        doubleAndSingleBreakSaves(dir);
        assertEquals(0, BlackwoodGpuRunner.scanExistingHighScore(dir, at("2026-11-09T00:00:00")));
    }

    @Test
    void aSaveWrittenExactlyAtTheCutoffCounts(@TempDir Path dir) throws IOException {
        save(dir, "Errors13_Base251_225731_000_RawBoard.txt", SWITCH);
        assertEquals(251, BlackwoodGpuRunner.scanExistingHighScore(dir, SWITCH));
    }

    @Test
    void theOldNumberedNamesAreFilteredTheSameWay(@TempDir Path dir) throws IOException {
        save(dir, "256_0a1b2c_1700000000.txt", DOUBLE_BREAK_ERA);
        save(dir, "250_0a1b2c_1700000001.txt", SINGLE_BREAK_ERA);
        assertEquals(256, BlackwoodGpuRunner.scanExistingHighScore(dir, null));
        assertEquals(250, BlackwoodGpuRunner.scanExistingHighScore(dir, SWITCH));
    }

    @Test
    void onlyTheRawBoardFilesSetTheHighScore(@TempDir Path dir) throws IOException {
        save(dir, "Errors13_Base254_112527_078_baseboard.txt", SINGLE_BREAK_ERA);
        save(dir, "Errors13_Base254_112527_078_physical_layout.txt", SINGLE_BREAK_ERA);
        save(dir, ".saved_completed_boards", SINGLE_BREAK_ERA);
        save(dir, "Errors13_Base249_112527_078_RawBoard.txt", SINGLE_BREAK_ERA);
        assertEquals(249, BlackwoodGpuRunner.scanExistingHighScore(dir, SWITCH));
    }

    @Test
    void aMissingFolderGivesZero(@TempDir Path dir) {
        assertEquals(0, BlackwoodGpuRunner.scanExistingHighScore(dir.resolve("not-there"), SWITCH));
    }

    @Test
    void aSingleBreakRunStartsAtTheSwitchAndADoubleBreakRunCountsEverything() {
        assertEquals(SWITCH, BlackwoodGpuRunner.highScoreSince(null, false));
        assertEquals(SWITCH, BlackwoodGpuRunner.highScoreSince("  ", false));
        assertNull(BlackwoodGpuRunner.highScoreSince(null, true));
    }

    @Test
    void aSettingWinsOverTheBreakMode() {
        assertNull(BlackwoodGpuRunner.highScoreSince("none", false));
        assertNull(BlackwoodGpuRunner.highScoreSince(" NONE ", false));
        assertEquals(at("2026-11-01T08:54:00"), BlackwoodGpuRunner.highScoreSince("2026-11-01T08:54:00", false));
        assertEquals(at("2026-11-01T08:54:00"), BlackwoodGpuRunner.highScoreSince("2026-11-01T08:54:00", true));
        assertEquals(at("2026-11-01T00:00:00"), BlackwoodGpuRunner.highScoreSince("2026-11-01", false));
    }

    @Test
    void anUnreadableSettingFallsBackToTheDefaultForTheMode() {
        assertEquals(SWITCH, BlackwoodGpuRunner.highScoreSince("yesterday", false));
        assertNull(BlackwoodGpuRunner.highScoreSince("2026-13-45", true));
    }
}
