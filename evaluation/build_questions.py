"""Hand-authored benchmark; attach exact excerpts from our pinned snapshot.

Run from the project root. This is data authoring, not part of retrieval.
"""
import json
from pathlib import Path

COMMIT = "83dc779b6e6f36316b4886a7ba460b687d5ae183"
C = "coworker/conversations.py"
A = "coworker/attachments.py"
B = "coworker/agents/base.py"
H = "coworker/agents/chat.py"

# Each tuple is: split, category, question, expected answer, evidence ranges.
# Ranges are hand-selected evidence units, independent of chunk boundaries.
ROWS = [
    ("dev", "identifier", "Where is is_safe_session_id defined?", "coworker/conversations.py:33 defines is_safe_session_id.", [(C,33,34)]),
    ("dev", "identifier", "Where is ConversationStore._read_jsonl implemented?", "ConversationStore._read_jsonl is in coworker/conversations.py at line 143.", [(C,143,146)]),
    ("dev", "identifier", "Where is ConversationStore._rewrite implemented?", "ConversationStore._rewrite is in coworker/conversations.py at line 284.", [(C,284,284)]),
    ("dev", "identifier", "Where is build_user_content defined?", "build_user_content is in coworker/attachments.py at lines 35-37.", [(A,35,37)]),
    ("dev", "identifier", "Where is reviewer_text defined?", "reviewer_text is in coworker/attachments.py at line 85.", [(A,85,85)]),
    ("dev", "identifier", "Where is Agent.build_tools defined?", "Agent.build_tools is in coworker/agents/base.py at line 64.", [(B,64,65)]),
    ("test", "identifier", "Where is title_from defined?", "title_from is in coworker/conversations.py at line 65.", [(C,65,66)]),
    ("test", "identifier", "Where is ConversationStore.rename implemented?", "ConversationStore.rename is in coworker/conversations.py at line 622.", [(C,622,625)]),
    ("test", "identifier", "Where is ConversationStore.delete implemented?", "ConversationStore.delete is in coworker/conversations.py at line 610.", [(C,610,614)]),
    ("test", "identifier", "Where is content_to_text defined?", "content_to_text is in coworker/attachments.py at line 123.", [(A,123,123)]),
    ("dev", "conceptual", "When reading a conversation log, does a malformed JSON line discard the whole history?", "No. Blank lines are skipped and each JSONDecodeError is caught; successfully parsed messages are returned.", [(C,153,161)]),
    ("dev", "conceptual", "How does a conversation-log rewrite avoid truncating the original file before the new contents are written?", "It writes the messages to a .tmp sibling and then replaces the original path with that file.", [(C,289,294)]),
    ("dev", "conceptual", "What does message construction return if no attachments are supplied?", "It strips the text (using an empty string for a falsey value) and returns that string.", [(A,44,47)]),
    ("dev", "conceptual", "What happens to message construction when every supplied attachment is rejected or empty?", "If no attachment was added, it returns the normalized plain text instead of a parts list.", [(A,44,45),(A,80,82)]),
    ("dev", "conceptual", "How are attached text-file contents hidden from the approval reviewer's view of a multipart message?", "Text parts beginning with the attachment prefix become a filename marker. Ordinary typed text is retained; the attachment body is omitted from that view.", [(A,108,114)]),
    ("dev", "conceptual", "What does an agent return when asked to build tools without a tool factory?", "Agent.build_tools returns an empty list when tool_factory is falsey; otherwise it calls the factory and converts its result to a list.", [(B,64,65)]),
    ("test", "conceptual", "How is a manually entered conversation title cleaned, and what happens if it becomes empty?", "Whitespace is collapsed, the result is capped at 120 characters, and an empty result returns False before updating the database.", [(C,623,625)]),
    ("test", "conceptual", "What is the display priority between manually renamed, automatically generated, and original conversation titles?", "A renamed row uses title. Otherwise auto_title wins when truthy, falling back to title.", [(C,60,62)]),
    ("test", "conceptual", "What resources does deleting a conversation remove, and what does the return value indicate?", "It deletes the database row, removes the persisted-message cache entry, and unlinks the log if it exists. The boolean reports whether a database row was deleted.", [(C,610,620)]),
    ("test", "conceptual", "When flattening message parts to text with image_placeholder set to an empty string, what happens to images and PDFs?", "Both image and file placeholder branches are skipped; text parts are joined and stripped.", [(A,134,140)]),
    ("dev", "multi_symbol", "How are conversation-file paths protected against a session id containing ../?", "The identifier must be a string matching 1-128 ASCII letters, digits, underscores or hyphens. _file rejects unsafe ids and separately checks that the resolved path's parent is the conversation directory.", [(C,30,34),(C,136,141)]),
    ("dev", "multi_symbol", "What must an image attachment satisfy to be included, including the size limit?", "Its URL must be a string starting with data:image/ and containing ;base64,. The URL length must be at most 12,000,000 characters.", [(A,18,18),(A,27,28),(A,58,62)]),
    ("dev", "multi_symbol", "Why does the Chat agent's base build_tools call return no tools?", "chat_agent constructs an Agent with tool_factory=None, and Agent.build_tools returns [] without a factory. This concerns base tools, not all tools that other runtime layers might add.", [(H,15,21),(B,64,65)]),
    ("test", "multi_symbol", "How is a fallback conversation title derived from a user message containing text and image parts?", "title_from flattens user content with image_placeholder='', skips empty text, and takes the first line capped at 60 characters from the first nonempty user message. content_to_text keeps text and omits image/file placeholders when that argument is empty. If none qualifies, the title is New session.", [(C,65,73),(A,127,141)]),
    ("test", "multi_symbol", "How does the title code keep a later automatic title update from overriding a manual rename?", "rename marks renamed=1; set_auto_title updates only rows with renamed=0; _display_title chooses title for renamed rows.", [(C,629,632),(C,644,647),(C,60,62)]),
]

UNANSWERABLE = [
    ("dev", "How many saved conversations are currently on my laptop?", "The snapshot contains storage logic, not the user's live database or a count of its rows."),
    ("dev", "What exact text is in my most recently uploaded attachment?", "Runtime user attachment contents are not established by this source snapshot."),
    ("dev", "What is the current balance of my model-provider account?", "Source code cannot establish the current state of the user's external billing account."),
    ("test", "What title did I give my latest conversation yesterday?", "The code describes title handling but does not contain the user's live conversation records."),
    ("test", "What was the measured p95 latency of conversation saving on my laptop this morning?", "This requires machine-specific measurements from that time; the source snapshot supplies no such observations."),
]


def main():
    snapshot = json.loads(Path("artifacts/snapshot.json").read_text(encoding="utf-8"))
    if snapshot["commit_sha"] != COMMIT or snapshot["scope"] != "coworker":
        raise ValueError("This benchmark requires its pinned OpenWorker commit and coworker scope")
    files = {f["path"]: f["text"].split("\n") for f in snapshot["files"]}
    questions = []
    for split, category, question, answer, ranges in ROWS:
        evidence = []
        for path, start, end in ranges:
            if not 1 <= start <= end <= len(files[path]):
                raise ValueError(f"Invalid range: {path}:{start}-{end}")
            evidence.append({"file_path": path, "start_line": start, "end_line": end,
                             "text": "\n".join(files[path][start-1:end])})
        questions.append({"id": f"ow-{len(questions)+1:03}", "split": split, "category": category,
                          "question": question, "answerable": True, "expected_answer": answer,
                          "evidence": evidence, "abstention_reason": None})
    for split, question, reason in UNANSWERABLE:
        questions.append({"id": f"ow-{len(questions)+1:03}", "split": split, "category": "unanswerable",
                          "question": question, "answerable": False,
                          "expected_answer": "Not found in this repository.",
                          "evidence": [], "abstention_reason": reason})
    dataset = {"version": 1, "repository_url": "https://github.com/andrewyng/openworker",
               "commit_sha": COMMIT, "scope": "coworker", "questions": questions}
    output = Path("evaluation/openworker.v1.json")
    output.write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(questions)} hand-authored questions to {output}")


if __name__ == "__main__":
    main()
