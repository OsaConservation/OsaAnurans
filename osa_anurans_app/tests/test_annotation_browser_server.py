import http.client
import json
import sqlite3
from contextlib import closing
from threading import Thread

import pytest
from osa_anurans_app.src.annotation_browser import BrowserData
from osa_anurans_app.src.annotation_browser_server import make_server
from osa_anurans_app.src.expert_queue import ExpertQueue


@pytest.fixture
def running(tmp_path):
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"0123456789")
    data = BrowserData({"snapshot": {}, "annotations": [{"row_id": "1"}]}, {"w1": wav})
    with make_server(data) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server, wav
        finally:
            server.shutdown()
            thread.join(timeout=3)
            assert not thread.is_alive()


def request(server, path, method="GET", headers=None, body=None):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
    connection.request(method, path, body=body, headers=headers or {})
    response = connection.getresponse()
    result = response.status, dict(response.getheaders()), response.read()
    connection.close()
    return result


def test_payload_head_and_lan_binding(running):
    server, _ = running
    assert server.server_address[0] == "0.0.0.0"
    status, headers, body = request(server, "/api/data")
    assert status == 200
    assert json.loads(body)["annotations"] == [{"row_id": "1"}]
    assert headers["Cache-Control"] == "no-store"
    assert request(server, "/api/data", "HEAD")[2] == b""


def test_expert_queue_allows_lan_host_and_requires_same_origin(tmp_path):
    report_id = "20261126T120000Z-0123abcd"
    report = tmp_path / "expert-suggestions" / report_id
    report.mkdir(parents=True)
    (report / "summary.json").write_text("{}", encoding="utf-8")
    (report / "suggestions.csv").write_text(
        "window_id,species_id,kind,saved_label,presence_score\n"
        "w1,FROG-A,check_label,absent,0.9\n",
        encoding="utf-8",
    )
    expert = ExpertQueue(tmp_path)
    with closing(sqlite3.connect(expert.decisions)) as connection:
        connection.execute("CREATE TABLE decisions (legacy TEXT)")
        connection.execute("INSERT INTO decisions VALUES ('discard me')")
        connection.commit()
    expert.discard_legacy_decisions()
    with make_server(BrowserData({}, {}), expert=expert) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            host = f"192.168.1.20:{server.server_port}"
            headers = {"Host": host}
            assert request(server, "/expert", headers=headers)[0] == 200
            assert request(server, "/api/expert", headers=headers)[0] == 200
            headers.update({"Content-Type": "application/json", "Origin": f"http://{host}"})
            review = {
                "report_id": report_id, "window_id": "w1", "expert_name": "Alex",
                "submission_id": "a" * 32, "answers": {"FROG-A": "present", "AGACAL": "unsure"},
            }

            def submit(**changes):
                return request(
                    server, "/api/expert/decision", "POST", headers,
                    body=json.dumps({**review, **changes}),
                )

            for _ in range(2):
                status, _, payload = submit()
                assert status == 200
                assert json.loads(payload) == {"saved": 2}
            assert submit(expert_name="Blair")[0] == 400
            assert submit(expert_name="   ")[0] == 400
            assert submit(window_id="outside-report")[0] == 400
            assert submit(
                expert_name="Blair", submission_id="b" * 32, answers={"FROG-A": "absent"}
            )[0] == 200
            queue = json.loads(request(server, "/api/expert", headers=headers)[2])
            assert queue["species_ids"] == [
                "AGACAL", "AGASPU", "BOAROS", "DENEBR", "DENMIC", "ENGPUS",
                "LEPFRA", "LEPINS", "LEPSAV", "PHYVIT", "SCIBOU", "SMIPHA",
            ]
            assert "decision" not in queue["clips"][0]["suggestions"][0]
            assert queue["clips"][0]["saved_answers"] == {}
            for expert_name, expected in (
                ("%20aLEX%20", {"FROG-A": "present", "AGACAL": "unsure"}),
                ("Blair", {"FROG-A": "absent"}),
                ("Casey", {}),
            ):
                status, _, payload = request(
                    server, "/api/expert", headers={**headers, "X-Expert-Name": expert_name}
                )
                assert status == 200
                assert json.loads(payload)["clips"][0]["saved_answers"] == expected
            headers["Origin"] = "http://other.test"
            assert submit()[0] == 403
            expert.discard_legacy_decisions()
            with closing(sqlite3.connect(expert.decisions)) as connection:
                assert connection.execute(
                    "SELECT expert_name, species_id, source, response FROM expert_annotations "
                    "ORDER BY expert_name, species_id"
                ).fetchall() == [
                    ("Alex", "AGACAL", "additional_species", "unsure"),
                    ("Alex", "FROG-A", "suggestion", "present"),
                    ("Blair", "FROG-A", "suggestion", "absent"),
                ]
                assert connection.execute(
                    "SELECT name FROM sqlite_master WHERE name = 'decisions'"
                ).fetchone() is None
        finally:
            server.shutdown()
            thread.join(timeout=3)


@pytest.mark.parametrize("header, expected", [
    ("bytes=2-4", b"234"), ("bytes=7-", b"789"),
    ("bytes=-3", b"789"), ("bytes=8-100", b"89"),
])
def test_media_ranges(running, header, expected):
    server, _ = running
    status, headers, body = request(server, "/media/w1.wav", headers={"Range": header})
    assert status == 206
    assert body == expected
    assert headers["Content-Range"].endswith("/10")
    assert headers["Accept-Ranges"] == "bytes"


@pytest.mark.parametrize("header", ["bytes=20-", "bytes=4-1", "bytes=-0", "bytes=0-1,4-5"])
def test_invalid_ranges(running, header):
    server, _ = running
    status, headers, body = request(server, "/media/w1.wav", headers={"Range": header})
    assert status == 416
    assert headers["Content-Range"] == "bytes */10"
    assert body == b""


def test_media_head_and_missing_after_start(running):
    server, wav = running
    assert request(server, "/media/w1.wav", "HEAD")[1]["Content-Length"] == "10"
    assert request(server, "/media/w1.wav")[2] == b"0123456789"
    wav.unlink()
    assert request(server, "/media/w1.wav")[0] == 404


@pytest.mark.parametrize("path", [
    "/media/unknown.wav", "/../README.md", "/%2e%2e/README.md",
    "/media/%2e%2e%2fclip.wav", "/shared/../annotate.js", "/catalog.sqlite",
])
def test_only_allowlisted_resources(running, path):
    server, _ = running
    assert request(server, path)[0] == 404


def test_shared_modules(running):
    server, _ = running
    assert request(server, "/shared/local-spectrogram.mjs")[0] == 200


def test_invalid_port():
    with pytest.raises(ValueError, match="Port"):
        make_server(BrowserData({}, {}), port=65536)


def test_occupied_port(running):
    server, _ = running
    with pytest.raises(OSError, match="Try --port"):
        make_server(BrowserData({}, {}), port=server.server_port)
