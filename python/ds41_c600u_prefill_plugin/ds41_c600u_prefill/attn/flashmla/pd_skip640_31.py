"""Apply the same regular first-chunk walk to 640-key sparse Prefill."""

from .pd_vector31 import start, g, STABLE
from .pd_skip31 import schedule, itinerary, STEPS
from .pd_release31 import release


def body(span, skip):
    assert skip in [64, 128] and span >= skip * 2
    a, _ = start(dict(grid=28))
    return schedule(release(a, dict(point=0)), span, skip=skip, keys=640)


def assembly(span, skip):
    return (
        (STABLE / "envelope.s.in")
        .read_text()
        .replace("@MAIN_BODY@", g.emit(body(span, skip)))
    )


if __name__ == "__main__":
    for skip in (64, 128):
        for span in STEPS:
            if span <= skip:
                continue
            for n in range(span, 2049, span):
                itinerary(span, n, skip)
            print(span, skip, len(assembly(span, skip)))
