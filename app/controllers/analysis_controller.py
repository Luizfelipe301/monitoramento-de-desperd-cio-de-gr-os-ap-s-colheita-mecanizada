from fastapi import APIRouter, Depends, File, UploadFile

from app.core.dependencies import get_current_tenant_user
from app.models import TenantUser
from app.schemas.analysis import ImageDetectionRead
from app.services.detection_service import MAX_IMAGE_UPLOAD_BYTES, detect_image
from app.services.automatic_segmentation_service import segment_automatically

router = APIRouter(prefix="/analyses", tags=["análises"])


@router.post("/detect", response_model=ImageDetectionRead)
def detect_uploaded_image(
    image: UploadFile = File(...),
    _user: TenantUser = Depends(get_current_tenant_user),
) -> ImageDetectionRead:
    image_data = image.file.read(MAX_IMAGE_UPLOAD_BYTES + 1)
    return detect_image(image_data)


@router.post("/segment", response_model=ImageDetectionRead)
def segment_uploaded_image(
    image: UploadFile = File(...),
    _user: TenantUser = Depends(get_current_tenant_user),
) -> ImageDetectionRead:
    image_data = image.file.read(MAX_IMAGE_UPLOAD_BYTES + 1)
    return segment_automatically(image_data)
