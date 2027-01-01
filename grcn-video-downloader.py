#!/usr/bin/env python3
"""GRCN local video downloader. Python 3.10+, yt-dlp, FFmpeg/ffprobe.
Only use for material you have permission to save. Never expose to the internet."""
import argparse
import html
import importlib.util
import ipaddress
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlencode, urlsplit

PLATFORMS = (
    "x.com", "twitter.com", "t.co", "instagram.com", "youtube.com", "youtu.be",
    "tiktok.com", "douyin.com", "iesdouyin.com", "bilibili.com", "b23.tv",
    "weibo.com", "weibo.cn", "xiaohongshu.com", "xhslink.com",
    "facebook.com", "fb.watch", "threads.net", "threads.com", "vimeo.com",
)
MAX_BYTES = 300 * 1024 * 1024
TOKEN = secrets.token_urlsafe(24)
LOCK = threading.Lock()
JOB = {}
ROOT = None

def valid_source(value):
    try:
        u = urlsplit(value.strip())
        host = (u.hostname or "").lower().rstrip(".")
        return (len(value) <= 4096 and u.scheme == "https" and not u.username
                and not u.password and u.port in (None, 443)
                and any(host == x or host.endswith("." + x) for x in PLATFORMS))
    except ValueError:
        return False

def set_job(**values):
    with LOCK:
        JOB.update(values)

def run_command(args, timeout):
    p = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=timeout)
    return p

def download_job(url, job_id, quality):
    work = ROOT / job_id
    try:
        work.mkdir()
        set_job(state="running", message="正在解析链接并下载视频（本机）…")
        limit = int(quality)
        fmt = (f"bv*[vcodec^=avc1][height<={limit}]+ba[acodec^=mp4a]/"
               f"b[ext=mp4][height<={limit}]/bv*[height<={limit}]+ba/b[height<={limit}]")
        cmd = [sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-playlist",
               "--playlist-items", "1", "--no-progress", "--no-overwrites",
               "--max-filesize", "300M", "--socket-timeout", "20", "--retries", "2",
               "--fragment-retries", "2", "--format", fmt, "--merge-output-format", "mp4",
               "--output", str(work / "source.%(ext)s"), "--", url]
        p = run_command(cmd, 600)
        sources = [x for x in work.glob("source.*") if x.is_file()
                   and x.suffix.lower() in (".mp4", ".mkv", ".webm", ".mov", ".m4v")]
        if p.returncode or len(sources) != 1:
            raise RuntimeError((p.stderr or p.stdout or "未下载到完整视频").strip()[-1400:])
        source = sources[0]
        if not 0 < source.stat().st_size <= MAX_BYTES:
            raise RuntimeError("视频超出300MB限制或内容为空，请选择较低清晰度。")
        set_job(state="running", message="正在检查编码，准备兼容 iPhone 的 MP4…")
        probe = run_command(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(source)], 30)
        if probe.returncode:
            raise RuntimeError("无法读取下载视频的媒体信息。")
        streams = json.loads(probe.stdout).get("streams", [])
        video = next((x for x in streams if x.get("codec_type") == "video"), None)
        audio = next((x for x in streams if x.get("codec_type") == "audio"), None)
        if not video:
            raise RuntimeError("链接未返回有效视频。")
        out = work / "GRCN_video.mp4"
        vc = ["-c:v", "copy"] if video.get("codec_name") == "h264" and video.get("pix_fmt") in ("yuv420p", "yuvj420p") else ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p"]
        ac = ["-c:a", "copy"] if audio and audio.get("codec_name") == "aac" else ["-c:a", "aac", "-b:a", "192k"]
        p = run_command(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                         "-i", str(source), "-map", "0:v:0", "-map", "0:a:0?",
                         *vc, *ac, "-movflags", "+faststart", str(out)], 600)
        if p.returncode or not out.is_file() or not 0 < out.stat().st_size <= MAX_BYTES:
            raise RuntimeError((p.stderr or "MP4 转换失败或成品超过300MB").strip()[-1400:])
        source.unlink(missing_ok=True)
        set_job(state="done", message="下载完成" + ("；原视频无音轨" if not audio else "，可保存到文件并导入 GRCN"), file=str(out), size=out.stat().st_size)
    except subprocess.TimeoutExpired:
        set_job(state="error", message="下载或转换超时，请检查网络或选择较短的视频。")
    except Exception as exc:
        set_job(state="error", message=str(exc)[-1600:])

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GRCN 本机视频下载</title><style>
*{box-sizing:border-box}body{font:16px/1.6 system-ui,sans-serif;background:#edf7fb;color:#183247;margin:auto;padding:20px;max-width:620px}
main{background:white;border:1px solid #c9e1ed;border-radius:14px;padding:20px}h1{font-size:22px;margin:0 0 10px}
input,select,button,a.action{font:inherit;border:1px solid #a9cbdc;border-radius:8px;padding:10px;max-width:100%}
input{width:100%}button,a.action{background:#007a9b;color:white;font-weight:650;text-decoration:none;cursor:pointer;display:inline-block}
button:disabled{opacity:.5}p{overflow-wrap:anywhere}#status{white-space:pre-wrap;background:#f0f6fa;padding:12px;border-radius:8px}
small{color:#526779} [hidden]{display:none!important}
</style><main><h1>GRCN 社交媒体视频下载</h1>
<p>在你的电脑本机解析视频，手机可通过同一 Wi-Fi 使用。无需第三方解析网站，不读取账号 Cookie。</p>
<label for="url">公开的单条视频链接</label><input id="url" type="url" placeholder="https://x.com/…/status/…" value="__URL__">
<p><label for="quality">清晰度上限 </label><select id="quality"><option value="1080">1080p</option><option value="720">720p</option><option value="480">480p</option></select></p>
<button id="start" type="button">解析并下载 MP4</button>
<p id="status" role="status">尚未开始</p><a id="save" class="action" hidden download="GRCN_video.mp4">保存 MP4 到本机／文件</a>
<p><small>仅下载有权保存的内容；不支持绕过登录、付费或 DRM 限制。平台更新可能导致解析失败。单条视频、300MB 上限。关闭电脑上的助手即停止服务。</small></p>
<p><a href="https://diyashi13.github.io/grcn-studio/" rel="noreferrer">返回 GRCN 字幕校对器</a></p></main>
<script>
const key=new URLSearchParams(location.search).get('key'),q='?key='+encodeURIComponent(key);
const el=id=>document.getElementById(id);let active=false,timer=null;
async function poll(){
  try{
    const r=await fetch('/status'+q,{cache:'no-store'});if(!r.ok)throw Error('助手连接失败');
    const j=await r.json();el('status').textContent=j.message||'尚未开始';active=j.state==='running';
    el('start').disabled=active;el('save').hidden=j.state!=='done';
    if(j.state==='done'){el('save').href='/download'+q+'&id='+encodeURIComponent(j.id);el('status').textContent+=' · '+(j.size/1048576).toFixed(1)+' MB'}
    if(active)timer=setTimeout(poll,1000);
  }catch(e){el('status').textContent=e.message+'；检查电脑助手是否仍在运行';el('start').disabled=false;active=false}
}
el('start').onclick=async()=>{
  if(active)return;clearTimeout(timer);active=true;el('start').disabled=true;el('save').hidden=true;
  try{const r=await fetch('/start'+q,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({url:el('url').value,quality:el('quality').value})});const j=await r.json();if(!r.ok)throw Error(j.message||'请求失败');await poll()}
  catch(e){el('status').textContent=e.message;active=false;el('start').disabled=false}
};poll();
</script></html>"""

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass  # Do not log URLs or access keys.

    def authorized(self):
        try:
            host = urlsplit("http://" + self.headers.get("Host", "")).hostname or ""
            if host != "localhost":
                addr = ipaddress.ip_address(host)
                if not (addr.is_loopback or addr.is_private):
                    return False
            supplied = parse_qs(urlsplit(self.path).query).get("key", [""])[0]
            return secrets.compare_digest(supplied, TOKEN)
        except ValueError:
            return False

    def send_content(self, data, typ="text/plain; charset=utf-8", status=200):
        if isinstance(data, str):
            data = data.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", typ)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, data, status=200):
        self.send_content(json.dumps(data, ensure_ascii=False), "application/json; charset=utf-8", status)

    def do_GET(self):
        if not self.authorized():
            return self.send_content("请使用电脑助手终端显示的完整访问地址（包含访问密钥）。", status=403)
        path = urlsplit(self.path).path
        query = parse_qs(urlsplit(self.path).query)
        if path == "/":
            return self.send_content(PAGE.replace("__URL__", html.escape(query.get("url", [""])[0][:4096], quote=True)), "text/html; charset=utf-8")
        if path == "/status":
            with LOCK:
                result = {k: v for k, v in JOB.items() if k != "file"}
            return self.send_json(result)
        if path == "/download":
            with LOCK:
                if JOB.get("state") != "done" or query.get("id", [""])[0] != JOB.get("id"):
                    return self.send_content("暂无可下载的视频", status=404)
                f = Path(JOB["file"])
                try:
                    stream = f.open("rb")
                except OSError:
                    return self.send_content("文件已不可用", status=404)
            with stream:
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Disposition", 'attachment; filename="GRCN_video.mp4"')
                self.send_header("Content-Length", str(os.fstat(stream.fileno()).st_size))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Referrer-Policy", "no-referrer")
                self.end_headers()
                try:
                    shutil.copyfileobj(stream, self.wfile, 256 * 1024)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            return
        self.send_content("Not found", status=404)

    def do_POST(self):
        if not self.authorized():
            return self.send_json({"message": "访问密钥无效"}, 403)
        if urlsplit(self.path).path != "/start":
            return self.send_json({"message": "Not found"}, 404)
        origin = self.headers.get("Origin")
        if origin and origin != "http://" + self.headers.get("Host", ""):
            return self.send_json({"message": "仅允许本机助手页面发起下载"}, 403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 8192:
                raise ValueError()
            data = json.loads(self.rfile.read(size))
            url = data["url"].strip()
            quality = str(data.get("quality", "1080"))
            if not valid_source(url) or quality not in ("1080", "720", "480"):
                raise ValueError()
        except (ValueError, KeyError, TypeError, AttributeError):
            return self.send_json({"message": "请输入受支持平台的完整 HTTPS 视频链接"}, 400)
        with LOCK:
            if JOB.get("state") == "running":
                return self.send_json({"message": "已有下载任务正在进行"}, 409)
            previous = JOB.get("id")
            job_id = secrets.token_hex(8)
            JOB.clear()
            JOB.update(id=job_id, state="running", message="准备下载…")
        if previous:
            shutil.rmtree(ROOT / previous, ignore_errors=True)
        threading.Thread(target=download_job, args=(url, job_id, quality), daemon=True).start()
        self.send_json({"id": job_id}, 202)

def lan_ip():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.connect(("192.0.2.1", 9))
            return sock.getsockname()[0]
        except OSError:
            return None

def main():
    global ROOT
    p = argparse.ArgumentParser(description="GRCN 本机视频下载助手")
    p.add_argument("--lan", action="store_true", help="允许同一可信 Wi-Fi 的手机访问；不要映射公网端口")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    if importlib.util.find_spec("yt_dlp") is None:
        sys.exit("请先运行：python3 -m pip install -U 'yt-dlp[default]'")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        sys.exit("请先安装 FFmpeg（包含 ffprobe），并添加至 PATH。")
    with tempfile.TemporaryDirectory(prefix="grcn-video-") as temp:
        ROOT = Path(temp)
        bind = "0.0.0.0" if args.lan else "127.0.0.1"
        server = ThreadingHTTPServer((bind, args.port), Handler)
        key = urlencode({"key": TOKEN})
        print("GRCN 本机地址： http://127.0.0.1:%s/?%s" % (args.port, key), flush=True)
        if args.lan:
            ip = lan_ip()
            if ip:
                print("手机同一 Wi-Fi 地址： http://%s:%s/?%s" % (ip, args.port, key), flush=True)
            print("仅在可信局域网使用，不要公开地址或访问密钥，不要映射公网端口。", flush=True)
        print("复制完整地址到 GRCN Studio，或直接在浏览器打开。Ctrl+C 停止。", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()

if __name__ == "__main__":
    main()
