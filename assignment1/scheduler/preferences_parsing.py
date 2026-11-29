"""Updated parsing.py which includes Preferences.txt"""
#TODO: make a unique parsing.py file and use it everywhere (or not?)

import re
from pathlib import Path
from typing import NamedTuple, Optional

def read_rows(path):
    """Yield the name and the comma-separated items inside the brackets."""
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            line = line.strip()
            if not line:
                continue
            match = re.fullmatch(r"([^\[\]]+?)\s*\[([^\[\]]*)\]", line)
            if match is None:
                raise ValueError(f"{path.name}, line {line_number}: expected Name [items]")
            name, contents = match.groups()
            items = [item.strip() for item in contents.split(",")] if contents.strip() else []
            yield name.strip(), items


"""Helper functions and clases to read preferences"""
class Window(NamedTuple):
    start: int
    end: int

class Preferences(NamedTuple):
    """Likes and dislikes of one teacher as hour windows (None if absent)."""
    likes: Optional[Window]      
    dislikes: Optional[Window]   

ROW_RE = re.compile(
    r"([^{}]+?)\s*"                                  # name
    r"\{\s*[\"“”]likes[\"“”]\s*:\s*\[([^\[\]]*)\]\s*,"      # likes list
    r"\s*[\"“”]dislikes[\"“”]\s*:\s*\[([^\[\]]*)\]\s*\}"    # dislikes list
)
def _split(contents):
    return [item.strip() for item in contents.split(",")] if contents.strip() else []

def _to_window(items, path, name):
    """[] -> None, [a, b] -> Window(a, b)."""
    if not items:
        return None
    if len(items) != 2:
        raise ValueError(f"{path.name}: {name} needs exactly [start, end], got {items}")
    start, end = map(int, items)
    if start >= end:
        raise ValueError(f"{path.name}: {name} has start >= end ({start}, {end})")
    return Window(start, end)

""""""


def read_preferences(path):
    """Yield the name and the comma-separated items inside the brackets, inside the braces"""
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            line = line.strip()
            if not line:
                continue
            match = ROW_RE.fullmatch(line)
            if match is None:
                raise ValueError(
                    f'{path.name}, line {line_number}: expected Name {{"likes": [...], "dislikes": [...]}}'
                )
            name, likes, dislikes = match.groups()
            yield name.strip(), _split(likes), _split(dislikes)


def parse_inputs(folder):
    """Return lectures, classroom opening hours, and teacher qualifications."""
    folder = Path(folder)
    lectures = []
    for course, durations in read_rows(folder / "Classes.txt"):
        for duration in durations:
            lectures.append((course.lower(), int(duration)))

    classrooms = {}
    for room, hours in read_rows(folder / "Classrooms.txt"):
        opening, closing = map(int, hours)
        classrooms[room] = (opening, closing)

    teachers = {}
    for teacher, courses in read_rows(folder / "Teachers.txt"):
        teachers[teacher] = [course.lower() for course in courses]

    # Added this part
    path = folder / "Preferences.txt"
    by_name = {}
    for name, likes, dislikes in read_preferences(path):
        if name not in teachers:
            raise ValueError(f"{path.name}: unknown teacher {name!r}")
        by_name[name] = Preferences(
            likes=_to_window(likes, path, name),
            dislikes=_to_window(dislikes, path, name),
        )

    # Index by teacher ID (order of Teachers.txt) to match decode();
    # teachers missing from the file have no preferences.
    preferences = {
        teacher_id: by_name.get(name, Preferences(None, None))
        for teacher_id, name in enumerate(teachers)
    }

    return {"lectures": lectures, "classrooms": classrooms, "teachers": teachers, "preferences": preferences}



if __name__ == "__main__":
    sample_folder = Path(__file__).resolve().parents[1] / "sem1_files"
    print(parse_inputs(sample_folder))
