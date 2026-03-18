from downloaders.base_downloader import BaseDownloader

class WaybackDownloader(BaseDownloader):
    SOURCE_NAME = "wayback"
    def download(self, job: dict) -> tuple[str | None, str]:
        # Placeholder for wayback machine downloader
        return None, "not_implemented"
