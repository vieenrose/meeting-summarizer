import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from summarizer.agent import AgentConfig, ReadingAgent, make_windows, parse_turn  # noqa: E402
from summarizer.ingest import Line  # noqa: E402

TRANSCRIPT = "\n".join([
    "[0:00] S1: 今天審查能源管理法。",
    "[0:20] S2: 行政院版第二條沒有意見。",
    "[5:00] S1: 第三條保留，下次再議。",
    "[5:30] S3: 預算刪減一億元。",
    "[40:00] S1: 第五條照案通過。",
    "[41:00] S2: 請經濟部兩週內提出報告。",
])


def count(text):
    return len(text)


class ParseTurnTest(unittest.TestCase):
    def test_grammar(self):
        turn = parse_turn("NOTE:\n- (DECISION) [5:00] S1: 第三條保留\n- [5:30] S3: 預算刪一億\n"
                          "LOOKBACK: [0:00]-[0:20]\nCORRECT note 1: 第二條其實有修正\n閒聊")
        self.assertEqual(turn.notes[0], ("DECISION", "5:00", "S1: 第三條保留"))
        self.assertEqual(turn.lookback, ("0:00", "0:20"))
        self.assertEqual(turn.corrections, [(1, "第二條其實有修正")])
        self.assertEqual(turn.rejected, ["閒聊"])

    def test_nothing_new(self):
        self.assertEqual(parse_turn("NOTHING-NEW: 只有程序發言").nothing_new, "只有程序發言")


class WindowsTest(unittest.TestCase):
    def test_in_order_packing(self):
        lines = [Line(i * 10, "S1", "字" * 30) for i in range(10)]
        windows = make_windows(lines, 100, count)
        self.assertEqual(sum(len(w) for w in windows), 10)
        self.assertEqual([l.start_s for w in windows for l in w], [i * 10 for i in range(10)])
        self.assertTrue(all(len(w) >= 1 for w in windows))


class FakeChat:
    """Scripted teacher: invents a timestamp in window 1, looks back in window 2, corrects in 3."""

    def __init__(self):
        self.calls = []

    def __call__(self, messages):
        self.calls.append(messages)
        last = messages[-1]["content"]
        if last.startswith("以下是整場會議"):
            return "1. 能源管理法第二條無異議 [0:20]\n2. 第三條保留 [5:00]\n3. 第五條通過，經濟部兩週內報告 [40:00] [41:00]"
        if "格式不符" in last:
            return "NOTE:\n- [0:00] S1: 開始審查能源管理法"
        if last.startswith("LOOKBACK 結果"):
            return "NOTE:\n- (NUMBER) [5:30] S3: 預算刪減一億元"
        if "WINDOW 1/" in last:
            return "NOTE:\n- [9:99] S1: 編造的時間"
        if "WINDOW 2/" in last:
            return "LOOKBACK: [0:00]-[0:20]"
        return "NOTE:\n- (DECISION) [40:00] S1: 第五條照案通過\nCORRECT note 1: 審查的是能源管理法部分條文"


class AgentTest(unittest.TestCase):
    def test_every_window_noted_and_citations_real(self):
        chat = FakeChat()
        agent = ReadingAgent(chat, count, AgentConfig(window_tokens=45))
        result = agent.run(TRANSCRIPT)
        self.assertGreaterEqual(result["windows"], 3)
        self.assertEqual(result["lookbacks"], 1)
        texts = [n["text"] for n in result["notes"]]
        self.assertFalse(any("編造" in t for t in texts))          # invented timestamp rejected
        self.assertTrue(any(n["corrects"] == 1 for n in result["notes"]))
        self.assertEqual(len(result["summary"]), 3)
        write_logs = [l for l in result["log"] if l.get("step") == "write"]
        self.assertEqual(write_logs[-1]["problems"], [])
        # No call ever contains a DONE instruction: the controller owns stopping.
        self.assertFalse(any("DONE" in m["content"] for c in chat.calls for m in c))



class NothingNewSuppressionTest(unittest.TestCase):
    """A window with real speech must never be lost to NOTHING-NEW (measured teacher failure)."""

    def test_long_window_falls_back_to_notes_without_prior_notes(self):
        long_text = "委員質詢預算刪減一億元，主席裁示照案通過。" * 12

        class Chat:
            def __init__(self):
                self.prompts = []

            def __call__(self, messages):
                self.prompts.append(messages[-1]["content"])
                if messages[-1]["content"].startswith("以下是整場會議"):
                    return "1. 預算案通過 [0:00]"
                if "NOTES" not in messages[-1]["content"]:      # notes-free fallback
                    return "NOTE:\n- [0:00] 主席: 預算刪減一億元照案通過"
                return "NOTHING-NEW: 與先前筆記重複"

        chat = Chat()
        agent = ReadingAgent(chat, count, AgentConfig(window_tokens=10_000))
        result = agent.run(f"[0:00] S1: {long_text}")
        self.assertEqual(result["windows_without_notes"], [])
        self.assertEqual(len(result["notes"]), 1)
        self.assertTrue(any(l.get("retry") == "no-notes-fallback" for l in result["log"]))
        # The window with speech must be told not to use the exit.
        self.assertTrue(any("不得輸出 NOTHING-NEW" in p for p in chat.prompts))

    def test_quiet_window_may_still_say_nothing_new(self):
        class Chat:
            def __call__(self, messages):
                if messages[-1]["content"].startswith("以下是整場會議"):
                    return "1. 無內容 [0:00]"
                return "NOTHING-NEW: 只有靜音"

        agent = ReadingAgent(Chat(), count, AgentConfig(window_tokens=10_000))
        result = agent.run("[0:00] S1: 好")
        self.assertEqual(result["notes"], [])
        self.assertFalse(any(l.get("retry") == "no-notes-fallback" for l in result["log"]))


if __name__ == "__main__":
    unittest.main()


class TolerantParserTest(unittest.TestCase):
    """The strict parser rejected 153 valid notes per session; every real shape must parse."""

    def test_note_line_shapes(self):
        for line in ["- [5:00] S1: 第三條保留",
                     "NOTE: [5:00] S1: 第三條保留",
                     "NOTE：[5:00] S1: 第三條保留",
                     "1. [5:00] S1: 第三條保留",
                     "[5:00] S1: 第三條保留",
                     "- (DECISION) [5:00] S1: 第三條保留",
                     "- （DECISION）［5:00］S1: 第三條保留"]:
            turn = parse_turn(line)
            self.assertEqual(len(turn.notes), 1, line)
            self.assertEqual(turn.notes[0][1], "5:00", line)
            self.assertEqual(turn.rejected, [], line)

    def test_actions_win_over_note_pattern(self):
        turn = parse_turn("NOTHING-NEW：只有點名\nLOOKBACK: ［0:00］-［5:00］\nCORRECT note 2：更正內容")
        self.assertEqual(turn.nothing_new, "只有點名")
        self.assertEqual(turn.lookback, ("0:00", "5:00"))
        self.assertEqual(turn.corrections, [(2, "更正內容")])
        self.assertEqual(turn.notes, [])

    def test_format_description_is_not_a_note(self):
        agent = ReadingAgent(lambda m: "", count, AgentConfig())
        notes = []
        turn = parse_turn("- [0:00] 身分或姓名: 帶有前因後果的完整句子筆記")
        added = agent._accept(turn, 1, [Line(0, "S1", "x")], notes)
        self.assertEqual(added, 0)
        self.assertTrue(any("copied the format" in r for r in turn.rejected))
