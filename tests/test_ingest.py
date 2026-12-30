import cv2
import functools
import subprocess
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import imageio_ffmpeg
import pytest

from app import ingest
from app.pose import extract_pose, read_frames


def make_video(path, seconds=2, size="320x240", extra=()):
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "lavfi",
                    "-i", f"color=c=gray:s={size}:r=30:d={seconds}", *extra, "-pix_fmt", "yuv420p",
                    str(path)], check=True)
    return path


def test_parse_time():
    assert ingest.parse_time("1:02") == 62
    assert ingest.parse_time("12.5") == 12.5
    assert ingest.parse_time("") is None
    with pytest.raises(ValueError):
        ingest.parse_time("-3")


@pytest.mark.parametrize("url", ["http://localhost/x", "file:///etc/passwd", "https://youtube.com.evil.com/v",
                                 "https://vimeo.com/1"])
def test_only_youtube_urls(url, tmp_path):
    assert not ingest.is_youtube_url(url)
    with pytest.raises(ValueError):
        ingest.download_youtube(url, tmp_path, None, None)


def test_start_end_trim(tmp_path):
    video = make_video(tmp_path / "a.mp4", seconds=3)
    times = [t for t, _ in read_frames(video, 1.0, 2.0)]
    assert times[0] == pytest.approx(1.0, abs=0.05) and times[-1] == pytest.approx(2.0, abs=0.05)


def test_rotated_phone_video_is_upright(tmp_path):
    flat = make_video(tmp_path / "flat.mp4", seconds=1)
    rotated = tmp_path / "rot.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-display_rotation", "90",
                    "-i", str(flat), "-c", "copy", str(rotated)], check=True)
    _, frame = next(read_frames(rotated))
    assert frame.shape[:2] == (320, 240)


def test_extract_on_video_without_people(tmp_path):
    seq = extract_pose(make_video(tmp_path / "a.mp4", seconds=1), slowmo=2.0)
    assert not seq.valid.any() and seq.t[-1] == pytest.approx(0.48, abs=0.05)


@pytest.fixture
def local_site(tmp_path):
    """Serves one 6-second video, so the downloader can be tested without the internet."""
    site = tmp_path / "site"
    site.mkdir()
    make_video(site / "clip.mp4", seconds=6)
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(site))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/clip.mp4"
    server.shutdown()


@pytest.mark.parametrize("start,end,seconds", [(2.0, 4.0, 2.0), (None, None, 6.0)])
def test_download_section_with_bundled_ffmpeg(local_site, tmp_path, start, end, seconds):
    folder = tmp_path / "out"
    folder.mkdir()
    times = [t for t, _ in read_frames(ingest.fetch(local_site, folder, start, end))]
    assert times[-1] - times[0] == pytest.approx(seconds, abs=0.2)


@pytest.mark.parametrize("codec", ["libx265", "libvpx-vp9"])
def test_phone_and_youtube_codecs_become_small_15_fps_h264(tmp_path, codec):
    source = tmp_path / "in.mov" if codec == "libx265" else tmp_path / "in.webm"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "lavfi",
                    "-i", "color=c=gray:s=1080x1920:r=60:d=3", "-c:v", codec, "-pix_fmt", "yuv420p", str(source)],
                   check=True)
    out = ingest.normalize(source, tmp_path, 1.0, 3.0)
    cap = cv2.VideoCapture(str(out))
    assert cap.get(cv2.CAP_PROP_FPS) == 15 and cap.get(cv2.CAP_PROP_FRAME_COUNT) == 30
    assert (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == (540, 960)


def test_an_unreadable_video_gives_a_clear_error(tmp_path):
    (tmp_path / "broken.mov").write_bytes(b"not a video")
    with pytest.raises(ValueError, match="could not be read"):
        ingest.normalize(tmp_path / "broken.mov", tmp_path)
