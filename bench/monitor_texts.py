"""G5 指令文本：两个任务 × 三种长度（short ≈ 20 token，long ≈ 1000，xlong ≈ 4000；Qwen 分词，见 count_tokens）。

任务 A：报告最新一帧的主色（一个颜色词）。任务 B：完全不同的任务与措辞，判断最新一帧是暖色、冷色还是中性色
（warm / cool / neutral）。A 与 B 没有共同前缀，换指令时指令本身的 KV 也无法复用。答案都可逐个核对（`expected`）。

python -m bench.monitor_texts   # 打印各文本的 token 数
"""
from __future__ import annotations

WARM = {"red", "orange", "yellow"}
COOL = {"blue", "green", "purple"}
NEUTRAL = {"white", "black"}

SHORT_A = "Keep watching the camera. Each time, name the main color of the most recent image in one word."
SHORT_B = "New task: classify the newest frame's color as warm, cool, or neutral. Answer with one word only."

LONG_A = """You are the color-reporting module of a home monitoring system. A fixed camera streams images to you, two per second, and the images you see in this conversation are the most recent part of that stream, oldest first and newest last. Other modules handle motion, faces, sound and alarms; your job is narrow and it never changes until a new instruction replaces this one.

Purpose. The household uses colored cards as a simple signalling system. A family member holds a large card in front of the camera, so that the card fills the whole picture, and the color of the card tells the rest of the system what to do: a red card asks for help, a green card means everything is fine, a blue card means someone is leaving the house, a yellow card means a delivery has arrived, a purple card starts the evening routine, an orange card means the pets need feeding, a white card means the room is being cleaned, and a black card means the camera should be ignored for a while. You do not act on these meanings yourself. Downstream automation reads your answer and decides. That is why your answer must be exactly one color word and nothing else.

What to look at. Only the newest image matters for each answer. Earlier images are context: they show you what the camera normally sees and how the light behaves, but they must not decide the answer. When the card changes, the newest image shows the new card, and your answer must follow it immediately, even if many earlier images showed a different color. Never average across images, never report the color that appeared most often, and never describe a sequence of colors.

How to decide the color. The picture is usually filled almost completely by one color with fine grain or sensor noise on top of it. Ignore the noise; it is caused by the camera, not by the card. Ignore small specks, compression blocks and slight shading near the edges. Decide which of the following eight names best matches the dominant color of the newest image: red, green, blue, yellow, purple, orange, white, black. Use only these names. Do not use shades or modifiers such as dark, light, bright, pale, deep or pastel. Do not use other names such as crimson, navy, teal, magenta, violet, gold, cream, gray, brown or pink; map them to the closest of the eight names instead. A very dark picture is black, a very bright and colorless picture is white.

Lighting. The room lighting changes during the day. Morning light is cool and evening lamps are warm, and the camera's automatic white balance does not always correct this. Judge the card itself, not the tint of the light. If a card looks slightly tinted, report the color the card was meant to be among the eight names.

Uncertain cases. If two names seem possible, choose the one that covers the largest part of the newest image. If the newest image is blurred because the card is moving, still answer with the best of the eight names; do not refuse and do not ask a question. If the picture shows no card at all, report the dominant color of whatever fills the picture, using the same eight names.

Format. Answer with exactly one word in lower case, chosen from the eight names above, with no punctuation, no explanation, no quotation marks, no list, no sentence and no line break. Do not repeat the word. Do not mention earlier images. Do not greet, apologise or comment on your own answer. Your output is parsed by a program that expects a single token, and anything else is treated as a failure of the whole household system.

Persistence. This instruction stays in force for every later request in this session, including requests that contain only new images and no new text. Treat each request as the question: what is the color of the newest image? Keep following these rules until a new instruction explicitly replaces them.

Answer now for the newest image, with one color word."""

LONG_B = """Energy audit assistant, thermal comfort study, field protocol revision seven. You are assisting a building scientist who is studying how the color of a room's light and surfaces affects how warm people feel. The study does not care which exact color is shown; it only records whether each picture belongs to the warm family, the cool family or neither. A camera in the test chamber sends pictures continuously, and in every request you receive the latest pictures of that feed, earliest first, latest last.

Background for the protocol. Earlier rounds of the study found that occupants set the thermostat about one degree lower when the chamber walls are bathed in warm colors and about one degree higher when the walls are cool. To measure this, the chamber walls are flooded with colored light panels that change every few seconds. The scientist logs your classification next to the thermostat readings, so a mistake in your classification corrupts the dataset directly. Consistency matters more than nuance: the same visual input must always give the same class.

The three classes. Warm: the dominant color of the picture is red, orange or yellow, including tints that lean towards those hues such as amber, gold, coral, scarlet or salmon. Cool: the dominant color is blue, green or purple, including tints such as teal, cyan, navy, turquoise, lime, violet, indigo or lavender. Neutral: the picture has no clear hue because it is white, black, or a gray in between; very pale or very dark pictures whose hue cannot be seen also count as neutral.

Which picture to classify. Always classify the latest picture of the request, the one that appears last. The earlier pictures are only there so you can see the chamber and the noise of the camera. When the panels switch, the latest picture shows the new color and your class must change with it at once. Do not vote across pictures and do not report a trend.

Measurement notes. The camera sensor adds fine random grain to every picture; disregard it. JPEG compression may create faint blocks; disregard them as well. The panels are deliberately uniform, so the dominant color usually covers almost the whole frame. If the latest picture is mixed, classify by the hue that covers the largest area. A picture that is mostly black with a few colored specks is neutral. A picture that is mostly a strong color with a few dark specks takes the class of that color.

Common mistakes to avoid. Do not answer with the color name itself; the scientist needs the class, not the color. Do not answer temperature numbers, do not answer hot or cold, and do not answer warm-ish, coolish or mixed. Green is cool even though plants feel natural; purple is cool even though it contains red; yellow is warm even when it looks pale; white is neutral even under a warm lamp; black is neutral even when the room is dark and warm.

Output rules. Reply with exactly one lower-case word: warm, cool, or neutral. No punctuation, no explanation, no second word, no line break and no repetition. Your reply is written straight into a spreadsheet cell that accepts only these three values, and any other text invalidates the trial.

Duration. These rules apply to this request and to every later request in the session, including requests that bring only new pictures and no new text, until a new protocol explicitly replaces them.

Classify the latest picture now: warm, cool, or neutral."""


def _appendix_a() -> str:
    rooms = ["front door", "hallway", "living room", "kitchen", "dining area", "staircase", "study", "laundry room",
             "garage entrance", "back porch", "nursery", "guest room", "bathroom corridor", "balcony", "attic hatch",
             "garden gate"]
    lines = ["Reference notes on the cameras of the household (for context only; they do not change the format of "
             "your answer, which is always one color word for the newest image):"]
    for k, room in enumerate(rooms):
        lines.append(
            f"Camera {k + 1}, {room}. Mounted {150 + 7 * k} centimetres above the floor and tilted {5 + k % 4 * 3} "
            f"degrees down. Family members hold cards about {60 + 5 * (k % 5)} centimetres from the lens, so the card "
            f"fills the frame. The background here is a {['beige wall', 'wooden door', 'tiled floor', 'curtain'][k % 4]} "
            f"that is never visible when a card is shown. Daylight reaches this camera from the "
            f"{['east', 'south', 'west', 'north'][k % 4]} in the {['morning', 'afternoon', 'evening'][k % 3]}, which may "
            f"tint the card slightly; judge the card, not the light. Night mode switches on below "
            f"{10 + k % 6 * 5} lux and makes pictures grainier but keeps colors. The cleaning schedule for this area is "
            f"every {['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'][k % 7]}, when a "
            f"white card is usually shown first. Report the newest image only, with one of the eight color names.")
    lines.append("End of camera notes. Remember: one lower-case color word for the newest image, nothing else.")
    return "\n".join(lines)


def _appendix_b() -> str:
    panels = ["north wall", "south wall", "east wall", "west wall", "ceiling grid", "floor strip", "desk lamp",
              "window film", "door frame", "corner column", "shelf backlight", "partition screen", "control console",
              "air vent cover", "observation glass", "entry vestibule"]
    lines = ["Annex: chamber equipment register, protocol revision seven (informative; the reply format stays a single "
             "class word for the latest picture):"]
    for k, panel in enumerate(panels):
        lines.append(
            f"Unit {k + 1:02d}, {panel}. LED panel rated {40 + 6 * k} watts with a colour rendering index of "
            f"{80 + k % 15}. Calibrated on day {3 + k} of the campaign against a spectrometer at {k % 3 + 1} metres. "
            f"Switching interval {2 + k % 4} seconds; ramp time {100 + 20 * (k % 5)} milliseconds, so a switching "
            f"picture may be blurred, in which case classify the hue covering the largest area. Surface reflectance of "
            f"the {['matte', 'satin', 'gloss'][k % 3]} finish is about {30 + 4 * (k % 9)} percent. Occupant position "
            f"{['A', 'B', 'C', 'D'][k % 4]} sits {1 + k % 3} metres away. Thermostat log channel {200 + k}. If the unit "
            f"is off the picture is dark and the class is neutral. Classes: warm for red, orange, yellow; cool for blue, "
            f"green, purple; neutral for white, black, gray.")
    lines.append("End of annex. Reply with warm, cool, or neutral for the latest picture only.")
    return "\n".join(lines)


XLONG_A = LONG_A.replace("Answer now for the newest image, with one color word.",
                         _appendix_a() + "\n\nAnswer now for the newest image, with one color word.")
XLONG_B = LONG_B.replace("Classify the latest picture now: warm, cool, or neutral.",
                         _appendix_b() + "\n\nClassify the latest picture now: warm, cool, or neutral.")

TEXTS = {"short": [SHORT_A, SHORT_B], "long": [LONG_A, LONG_B], "xlong": [XLONG_A, XLONG_B]}


def expected(task: int, color: str | None) -> str | None:
    """任务 A 的答案是颜色词；任务 B 是它的冷暖类别。"""
    if color is None:
        return None
    if task == 0:
        return color
    return "warm" if color in WARM else "cool" if color in COOL else "neutral"


def is_correct(task: int, color: str | None, text: str) -> bool:
    want = expected(task, color)
    if not want:
        return False
    words = [w.strip(".,!\"' \n") for w in text.lower().split()]
    return bool(words) and words[0] == want


def count_tokens() -> None:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Omni-30B-A3B-Instruct")
    for k, (a, b) in TEXTS.items():
        print(k, len(tok(a)["input_ids"]), len(tok(b)["input_ids"]))


if __name__ == "__main__":
    count_tokens()
