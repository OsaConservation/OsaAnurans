"""Write clip predictions and summarize local-hour detection activity."""

import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, timedelta

import numpy as np

CLIP_COLUMNS = (
    "window_id", "recording_id", "site_id", "source_path", "filename",
    "recording_start", "start_seconds", "end_seconds", "clip_start", "valid_audio_seconds",
)


@dataclass
class Hour:
    positive: np.ndarray
    recordings: int = 0


class Activity:
    def __init__(self, species_ids):
        self.species_ids = species_ids
        self.hours = defaultdict(lambda: Hour(np.zeros(len(species_ids), dtype=int)))

    def write_clips(self, writer, source, windows, scores, calls):
        recording = source.recording
        for window, probabilities, detections in zip(windows, scores, calls, strict=True):
            start = None
            if source.start is not None:
                instant = source.start.astimezone(UTC) + timedelta(seconds=window.start_seconds)
                start = instant.astimezone(source.start.tzinfo)
            duration = (
                min(window.end_sample, recording.frames) - window.start_sample
            ) / window.sample_rate
            predictions = [
                value for score, call in zip(probabilities, detections, strict=True)
                for value in (float(score), int(call))
            ]
            writer.writerow([
                window.window_id, recording.recording_id, source.site, recording.path,
                recording.path.name, source.start.isoformat() if source.start else None,
                window.start_seconds, window.end_seconds, start.isoformat() if start else None,
                duration, *predictions,
            ])
        self.add_recording(source.site, source.start, calls.any(axis=0))

    def add_recording(self, site, start, detected):
        if not site or start is None:
            return
        for location in (site, None):
            hour = self.hours[location, start.hour]
            hour.recordings += 1
            hour.positive += detected

    def save(self, directory):
        sites = sorted({site for site, _ in self.hours if site is not None}, key=str.casefold)
        panels = [None, *sites]
        with (directory / "calling_activity.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "species_id", "scope", "site_id", "hour", "scored_recordings",
                "positive_recordings",
            ])
            for index, species in enumerate(self.species_ids):
                for site in panels:
                    for hour in range(24):
                        counts = self.hours.get((site, hour))
                        writer.writerow([
                            species, "overall" if site is None else "site", site, hour,
                            counts.recordings if counts else 0,
                            int(counts.positive[index]) if counts else 0,
                        ])
        graphs = directory / "graphs"
        graphs.mkdir()
        overall = []
        for index, species in enumerate(self.species_ids):
            site_max = max(
                (counts.positive[index] for (site, _), counts in self.hours.items()
                 if site is not None),
                default=0,
            )
            self._save_figure(graphs / f"{species}.png", species, [
                (site, index, site or "All sites", site_max if site is not None else None)
                for site in panels
            ])
            overall.append((None, index, species, None))
        self._save_figure(graphs / "Overall.png", "Calling activity across all sites", overall)

    def _save_figure(self, path, title, panels):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.ticker import MaxNLocator

        columns = min(3, len(panels))
        rows = math.ceil(len(panels) / columns)
        figure = Figure(figsize=(4.4 * columns, 2.8 * rows + 0.8), layout="constrained")
        FigureCanvasAgg(figure)
        axes = figure.subplots(rows, columns, sharex=True, squeeze=False)
        figure.suptitle(title)
        if not self.hours:
            axes[0, 0].set_axis_off()
            axes[0, 0].text(0.5, 0.5, "No recordings with site and timestamp", ha="center")
        else:
            figure.supxlabel("Recording start hour (local time)")
            figure.supylabel("Recordings with at least one positive clip")
            for axis, (site, index, label, site_max) in zip(axes.flat, panels):
                sampled = [
                    (hour, self.hours[site, hour])
                    for hour in range(24) if (site, hour) in self.hours
                ]
                hours = [hour for hour, _ in sampled]
                positives = [counts.positive[index] for _, counts in sampled]
                axis.bar(hours, positives, width=0.8, color="#267467")
                axis.scatter(hours, positives, s=8, color="#16483f", zorder=3, clip_on=False)
                maximum = max(positives) if site_max is None else site_max
                axis.set(
                    title=label,
                    xlim=(-0.5, 23.5), ylim=(0, max(1, maximum * 1.1)),
                    xticks=[0, 4, 8, 12, 16, 20, 23],
                )
                axis.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
                axis.grid(axis="y", alpha=0.2)
                axis.tick_params(labelbottom=True)
        for axis in list(axes.flat)[1 if not self.hours else len(panels):]:
            axis.set_visible(False)
        figure.savefig(path, dpi=150)


def clip_header(species_ids):
    return [
        *CLIP_COLUMNS,
        *(column for species in species_ids for column in (f"{species}_prob", f"{species}_call")),
    ]
