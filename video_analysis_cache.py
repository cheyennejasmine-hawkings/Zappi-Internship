"""
Video analysis cache system for storing and retrieving analysis results.
"""
import os
import json
import time
import hashlib
from typing import Dict, Any, Optional
from datetime import datetime, timedelta

class VideoAnalysisCache:
    """Caches video analysis results with TTL support"""
    
    def __init__(
        self,
        cache_dir: str = "video_cache",
        ttl_days: int = 30,
        max_size_gb: float = 1.0
    ):
        """
        Initialize cache system
        
        Args:
            cache_dir: Directory to store cache files
            ttl_days: Days to keep cache entries
            max_size_gb: Maximum cache size in GB
        """
        self.cache_dir = cache_dir
        self.ttl = timedelta(days=ttl_days)
        self.max_size = max_size_gb * 1024 * 1024 * 1024  # Convert to bytes
        
        # Create cache directory if needed
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)
            
        # Initialize metadata
        self.metadata_file = os.path.join(cache_dir, "metadata.json")
        self.metadata = self._load_metadata()
        
        # Clean expired entries
        self._clean_expired()
        
    def _load_metadata(self) -> Dict[str, Any]:
        """Load cache metadata"""
        if os.path.exists(self.metadata_file):
            try:
                with open(self.metadata_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                print(f"Error loading cache metadata: {e}")
        return {
            "entries": {},
            "size": 0,
            "last_cleanup": None
        }
        
    def _save_metadata(self) -> None:
        """Save cache metadata"""
        try:
            with open(self.metadata_file, 'w') as f:
                json.dump(self.metadata, f, indent=2)
        except Exception as e:
            print(f"Error saving cache metadata: {e}")
            
    def _get_cache_key(self, video_url: str) -> str:
        """Generate cache key from video URL"""
        return hashlib.sha256(video_url.encode()).hexdigest()
        
    def _get_cache_path(self, cache_key: str) -> str:
        """Get full path for cache file"""
        return os.path.join(self.cache_dir, f"{cache_key}.json")
        
    def _is_expired(self, timestamp: float) -> bool:
        """Check if cache entry is expired"""
        entry_time = datetime.fromtimestamp(timestamp)
        return datetime.now() - entry_time > self.ttl
        
    def _clean_expired(self) -> None:
        """Remove expired cache entries"""
        now = datetime.now()
        last_cleanup = self.metadata.get("last_cleanup")
        
        # Only clean once per day
        if last_cleanup and \
           datetime.fromtimestamp(last_cleanup) > now - timedelta(days=1):
            return
            
        expired = []
        for key, entry in self.metadata["entries"].items():
            if self._is_expired(entry["timestamp"]):
                expired.append(key)
                
        for key in expired:
            self._remove_entry(key)
            
        self.metadata["last_cleanup"] = now.timestamp()
        self._save_metadata()
        
    def _remove_entry(self, cache_key: str) -> None:
        """Remove a cache entry"""
        try:
            cache_path = self._get_cache_path(cache_key)
            if os.path.exists(cache_path):
                # Update total size
                self.metadata["size"] -= os.path.getsize(cache_path)
                os.remove(cache_path)
                
            if cache_key in self.metadata["entries"]:
                del self.metadata["entries"][cache_key]
                
        except Exception as e:
            print(f"Error removing cache entry: {e}")
            
    def _make_space(self, needed_size: int) -> None:
        """Remove old entries to make space"""
        if needed_size > self.max_size:
            raise ValueError("Required size exceeds maximum cache size")
            
        # Sort entries by timestamp
        entries = sorted(
            self.metadata["entries"].items(),
            key=lambda x: x[1]["timestamp"]
        )
        
        while self.metadata["size"] + needed_size > self.max_size and entries:
            key, _ = entries.pop(0)
            self._remove_entry(key)
            
    def get(self, video_url: str) -> Optional[Dict[str, Any]]:
        """
        Get cached analysis results for a video
        
        Args:
            video_url: URL of the video
            
        Returns:
            Cached results or None if not found/expired
        """
        cache_key = self._get_cache_key(video_url)
        
        # Check if entry exists and is not expired
        entry = self.metadata["entries"].get(cache_key)
        if not entry or self._is_expired(entry["timestamp"]):
            return None
            
        # Load cached results
        try:
            cache_path = self._get_cache_path(cache_key)
            with open(cache_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error reading cache entry: {e}")
            return None
            
    def set(self, video_url: str, results: Dict[str, Any]) -> None:
        """
        Cache analysis results for a video
        
        Args:
            video_url: URL of the video
            results: Analysis results to cache
        """
        try:
            # Prepare cache entry
            cache_key = self._get_cache_key(video_url)
            cache_path = self._get_cache_path(cache_key)
            
            # Convert results to JSON
            json_data = json.dumps(results, indent=2)
            needed_size = len(json_data.encode())
            
            # Make space if needed
            self._make_space(needed_size)
            
            # Save results
            with open(cache_path, 'w') as f:
                f.write(json_data)
                
            # Update metadata
            self.metadata["entries"][cache_key] = {
                "timestamp": time.time(),
                "url": video_url
            }
            self.metadata["size"] += needed_size
            
            self._save_metadata()
            
        except Exception as e:
            print(f"Error caching results: {e}")
            
    def clear(self) -> None:
        """Clear all cache entries"""
        try:
            for key in list(self.metadata["entries"].keys()):
                self._remove_entry(key)
                
            self.metadata["size"] = 0
            self._save_metadata()
            
        except Exception as e:
            print(f"Error clearing cache: {e}")

def main():
    """Example usage"""
    # Initialize cache
    cache = VideoAnalysisCache(
        cache_dir="video_cache",
        ttl_days=30,
        max_size_gb=1.0
    )
    
    # Example video URL and results
    video_url = "https://example.com/video.mp4"
    example_results = {
        "objects": ["person", "car", "phone"],
        "captions": ["Person using phone near car"],
        "timestamp": time.time()
    }
    
    # Cache results
    cache.set(video_url, example_results)
    
    # Retrieve from cache
    cached = cache.get(video_url)
    if cached:
        print("Retrieved from cache:")
        print(json.dumps(cached, indent=2))
    else:
        print("Not found in cache")
        
if __name__ == "__main__":
    main()