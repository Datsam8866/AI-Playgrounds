def music_volume(clips):
    expression = str(clips[-1]["background_music_volume"])
    for current, following in reversed(list(zip(clips, clips[1:]))):
        start = following["timeline_position"]
        gain = current["background_music_volume"]
        expression = f"if(lt(t,{start:.8f}),{gain},{expression})"
    return f"volume='{expression}':eval=frame"


def mix_filter(plan, sample_rate, music, retry=False):
    duration = plan["expected_duration"]
    original = f"[0:a]aformat=sample_rates={sample_rate}:channel_layouts=stereo,apad"
    if music:
        graph = (
            f"{original},asplit[dialog][side];"
            f"[1:a]aformat=sample_rates={sample_rate}:channel_layouts=stereo,"
            f"atrim=duration={duration:.8f},{music_volume(plan['clips'])},"
            f"afade=t=in:d=0.2,afade=t=out:st={max(0, duration - 0.35):.8f}:d=0.35[bed];"
            "[bed][side]sidechaincompress=threshold=0.025:ratio=6:attack=20:release=300[ducked];"
            "[dialog][ducked]amix=inputs=2:duration=first:normalize=0,"
        )
    else:
        graph = f"{original},"
    peak = -3.5 if retry else -2.0
    return (
        f"{graph}loudnorm=I=-16:LRA=11:TP={peak},aresample={sample_rate},"
        f"apad,atrim=duration={duration:.8f}[mixed]"
    )
