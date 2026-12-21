from .common import command


SDR_TAGS = "setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709"


def color_filter(metadata):
    if not metadata["hdr"]:
        return ""
    return (
        "zscale=transfer=linear:npl=100,format=gbrpf32le,"
        "tonemap=tonemap=hable:desat=2,"
        "zscale=primaries=bt709:transfer=bt709:matrix=bt709:range=limited,"
    )


def create_proxy(ffmpeg, source, target, record, width):
    command(
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", source,
        "-map", "0:V:0", "-an", "-filter_threads", 2,
        "-vf", f"{color_filter(record['metadata'])}scale={width}:-2,fps=12,format=yuv420p",
        "-c:v", "libx264", "-preset", "ultrafast", "-threads", 2, target,
    )
