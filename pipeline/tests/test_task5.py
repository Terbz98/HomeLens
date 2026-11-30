import numpy as np
import pytest
from PIL import Image
from core.task5_rent import scale_rent
from core.house_crop import bearing, signed_offset, house_view, panorama_view


def test_house_rent_varies_at_same_location():
    assert scale_rent(600000,800000,3200)==2400
    assert scale_rent(1000000,800000,3200)==4000


@pytest.mark.parametrize('bad',[None,0,-1,float('nan'),float('inf'),'invalid'])
def test_invalid_rent_inputs(bad):
    assert scale_rent(600000,bad,3200) is None


def test_angles_wrap_and_bearing():
    assert signed_offset(350,10)==20
    assert signed_offset(10,350)==-20
    assert bearing(47,-122,48,-122)==pytest.approx(0)


def test_normal_crop_moves_with_target():
    a=np.zeros((200,400,3),np.uint8); a[:,:200,0]=255;a[:,200:,2]=255
    im=Image.fromarray(a)
    left=np.asarray(house_view(im,-20));right=np.asarray(house_view(im,20))
    assert left[:,:,0].mean()>left[:,:,2].mean()
    assert right[:,:,2].mean()>right[:,:,0].mean()
    with pytest.raises(ValueError):house_view(im,60)
    with pytest.raises(ValueError):house_view(im,None)


def test_panorama_seam_and_direction():
    a=np.zeros((100,200,3),np.uint8);a[:,:50,0]=255;a[:,150:,0]=255;a[:,50:150,1]=255
    im=Image.fromarray(a)
    center=np.asarray(panorama_view(im,0,size=64));seam=np.asarray(panorama_view(im,180,size=64))
    assert center[:,:,1].mean()>250
    assert seam[:,:,0].mean()>250
    with pytest.raises(ValueError):panorama_view(Image.new('RGB',(100,100)),0)


def test_manual_crop():
    im=Image.new('RGB',(400,200));assert house_view(im,None,box=(.25,.1,.75,.9)).size==(200,160)
