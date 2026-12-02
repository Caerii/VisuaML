"""Optional local Brain-Score adapter for one immutable native prediction arm."""

import numpy as np

from brainscore_core.supported_data_standards.brainio.assemblies import (
    BehavioralAssembly,
)
from brainscore_language.artificial_subject import ArtificialSubject

from .common import digest, read


class RegisteredSubject(ArtificialSubject):
    """Return predictions keyed to registered stimuli with exact text and order checks."""

    def __init__(self, manifest, prediction, arm, story):
        native = read(prediction)
        if native["manifest_sha256"] != digest(manifest):
            raise ValueError(
                "Prediction manifest does not match the requested subject."
            )
        registered = [r for r in read(manifest)["rows"] if r["story"] == story]
        indexed = {r["id"]: r for r in native["rows"] if r["story"] == story}
        if len(registered) != len(indexed) or len({r["id"] for r in registered}) != len(
            registered
        ):
            raise ValueError(
                "Stimuli must have unique IDs and exactly one output per ID."
            )
        self._rows = tuple(
            (
                r["id"],
                r["word"],
                r["story"],
                r["zone"],
                float(np.mean(indexed[r["id"]]["arms"][arm]["bits"])),
            )
            for r in registered
        )
        self._identifier = f"visuaml-{native['checkpoint'][1]}-{arm}-story{story}"
        self._task_started = False

    def identifier(self):
        return self._identifier

    def start_behavioral_task(self, task):
        if task != ArtificialSubject.Task.reading_times:
            raise NotImplementedError(task)
        self._task_started = True

    def start_neural_recording(self, recording_target, recording_type):
        raise NotImplementedError((recording_target, recording_type))

    def digest_ids(self, ids, words):
        if not self._task_started:
            raise RuntimeError("Start the reading_times task first.")
        if list(zip(ids, words, strict=True)) != [(r[0], r[1]) for r in self._rows]:
            raise ValueError("Registered stimulus IDs, text, or order do not match.")
        assembly = BehavioralAssembly(
            [r[4] for r in self._rows],
            dims=["presentation"],
            coords={
                k: ("presentation", [r[i] for r in self._rows])
                for i, k in enumerate(("stimulus_id", "word", "story_id", "word_id"))
            },
            attrs={"units": "bits", "measure": "native teacher-forced word surprisal"},
        )
        return {"behavior": assembly, "neural": None}

    def digest_text(self, text):
        if isinstance(text, str):
            raise ValueError(
                "Pass the full registered sequence, not one isolated word."
            )
        return self.digest_ids([r[0] for r in self._rows], text)
