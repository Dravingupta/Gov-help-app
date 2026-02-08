from datetime import datetime, timedelta
import PIL.Image
from PIL.ExifTags import TAGS

class FraudService:
    def __init__(self, min_time_gap_hours=1):
        self.min_time_gap_hours = min_time_gap_hours

    def get_exif_data(self, image: PIL.Image.Image):
        exif_data = {}
        info = image.getexif()
        if info:
            for tag, value in info.items():
                decoded = TAGS.get(tag, tag)
                exif_data[decoded] = value
        return exif_data

    def check_metadata(self, img1: PIL.Image.Image, img2: PIL.Image.Image):
        flags = []
        trust_score = 100
        
        exif1 = self.get_exif_data(img1)
        exif2 = self.get_exif_data(img2)
        
        # Check for camera model mismatch
        model1 = exif1.get("Model")
        model2 = exif2.get("Model")
        
        if model1 and model2 and model1 != model2:
            flags.append("Camera mismatch detected")
            trust_score -= 50
            
        # Check original datetime if available
        date1_str = exif1.get("DateTimeOriginal") or exif1.get("DateTime")
        date2_str = exif2.get("DateTimeOriginal") or exif2.get("DateTime")
        
        if date1_str and date2_str:
            try:
                # Format usually: "YYYY:MM:DD HH:MM:SS"
                fmt = "%Y:%m:%d %H:%M:%S"
                dt1 = datetime.strptime(date1_str, fmt)
                dt2 = datetime.strptime(date2_str, fmt)
                
                diff = dt2 - dt1
                if diff.total_seconds() < self.min_time_gap_hours * 3600:
                    flags.append(f"Time gap too small ({diff.total_seconds()/3600:.2f} hours)")
                    trust_score -= 30
            except:
                pass # Date parsing failed
        else:
            # If no EXIF date, slightly lower trust
            trust_score -= 10
            
        return {
            "trust_score": max(0, trust_score),
            "flags": flags
        }
