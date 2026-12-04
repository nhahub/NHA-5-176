"""In-memory upload validation. No upload persistence."""
import io
from PIL import Image,ImageOps,UnidentifiedImageError
MAX_BYTES=10*1024*1024
MAX_PIXELS=20_000_000

def decode_upload(data,filename='upload.jpg'):
    if not data or len(data)>MAX_BYTES: raise ValueError('Upload must be nonempty and at most 10 MB')
    extension=filename.lower().rsplit('.',1)[-1] if '.' in filename else ''
    if extension not in ('png','jpg','jpeg'): raise ValueError('Only PNG or JPEG supported')
    if data.startswith(b'\x89PNG\r\n\x1a\n'): expected='PNG'
    elif data.startswith(b'\xff\xd8\xff'): expected='JPEG'
    else: raise ValueError('Invalid PNG/JPEG signature')
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format!=expected: raise ValueError('Image signature/decoder mismatch')
            if image.width<16 or image.height<16 or image.width*image.height>MAX_PIXELS:
                raise ValueError('Unsupported image dimensions')
            image.load()
            result=ImageOps.exif_transpose(image).convert('RGB').copy()
    except (OSError,UnidentifiedImageError,Image.DecompressionBombError) as exc:
        raise ValueError('Cannot decode image safely') from exc
    return result
