import pytest
import numpy as np
from calc.calc import Calc

# Create a basic Calc object for use in entire test session
@pytest.fixture(scope="session")
def calc():
    return Calc()

def test_set_current_image(calc):
    with open('api/images/test_image.png', 'rb') as f:
        calc.set_current_image(f.read())
    assert calc.current_image is not None

def test_set_current_wind_direction_bad(calc):
    with pytest.raises(ValueError):
        calc.set_current_wind_direction(500)
    with pytest.raises(ValueError):
        calc.set_current_wind_direction(-500)

def test_set_current_wind_direction_good(calc):
    calc.set_current_wind_direction(0)
    assert calc.wind_direction == 0

def test_set_current_latitude_bad(calc):
    with pytest.raises(ValueError):
        calc.set_current_latitude(100)
    with pytest.raises(ValueError):
        calc.set_current_latitude(-100)

def test_set_current_latitude_good(calc):
    calc.set_current_latitude(0)
    assert calc.latitude == 0

def test_set_current_longitude_bad(calc):
    with pytest.raises(ValueError):
        calc.set_current_longitude(200)
    with pytest.raises(ValueError):
        calc.set_current_longitude(-200)

def test_set_current_longitude_good(calc):
    calc.set_current_longitude(0)
    assert calc.longitude == 0

def test_preprocess_image(calc):
    # setup
    test_set_current_image(calc)
    # test
    calc.preprocess_image()
    assert calc.current_image.shape == (1, 3, 512, 1024) # Tensor shape of output mask

# compute_new_mask function calls process_mask functions to this test is testing both
def test_compute_new_mask(calc):
    # setup
    test_set_current_image(calc)
    # test
    calc.compute_new_mask()
    assert calc.mask.shape == (512, 1024) # Tensor shape of output mask

def test_ignore_occlusion_zone_no_input(calc):
    # setup
    calc.current_image = None
    assert calc.current_image is None
    test_set_current_image(calc)
    calc.compute_new_mask()
    # test
    calc.ignore_occlusion_zone()
    assert (calc.mask[380:, :] == 255).all()

def test_ignore_occlusion_zone_with_input(calc):
    # setup
    calc.current_image = None
    assert calc.current_image is None
    test_set_current_image(calc)
    calc.compute_new_mask()
    occlusion_zone = np.zeros((256, 1024))
    occlusion_zone[100:200, 400:600] = 1  # create a small occlusion patch
    mask_before = calc.mask.clone() if hasattr(calc.mask, 'clone') else np.copy(calc.mask)

    # test
    calc.ignore_occlusion_zone(occlusion_zone=occlusion_zone)
    # Inside occlusion zone should be 255
    assert (calc.mask[:256, :1024][occlusion_zone != 0] == 255).all()
    # Outside occlusion zone should be unchanged
    unchanged_mask = mask_before[:256, :1024][occlusion_zone == 0]
    after_mask = calc.mask[:256, :1024][occlusion_zone == 0]
    assert np.array_equal(unchanged_mask, after_mask)
    

def test_closest_black_pixel(calc):
    black_array = np.zeros((50, 100))
    closest_pixel = calc.closest_black_pixel(black_array)
    assert closest_pixel == 49 # the last row of the array (0-49)

    white_array = np.ones((50, 100))
    closest_pixel = calc.closest_black_pixel(white_array)
    assert closest_pixel == 0

def test_calculate_distance(calc):
    random_integer = np.random.randint(256, 512)
    distance = calc.calculate_distance(random_integer)
    assert isinstance(distance, float)

def test_distance_estimation(calc):
    # setup
    calc.distances.clear()
    assert len(calc.distances) == 0
    test_set_current_image(calc)
    test_compute_new_mask(calc)
    # test
    assert len(calc.distances) == calc.NUM_SEGMENTS
    assert isinstance(calc.distances, dict)

def test_get_distances(calc):
    # setup
    test_set_current_image(calc)
    test_compute_new_mask(calc)
    # test
    assert calc.get_distances() == calc.distances