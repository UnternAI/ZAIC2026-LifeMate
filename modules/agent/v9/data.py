"""Runtime input helpers; no dataset or environment loading."""
def allowed_tools(item):
    names = [t for app in item["context"]["installed_apps"].values() for t in app["tools"]]
    return list(dict.fromkeys(names + ["sys.ask_missing_info"]))

def user_audio_paths(item):
    return [h["audio"] for h in item.get("history", []) if h.get("role") == "user" and h.get("audio")] + [item["audio"]]
