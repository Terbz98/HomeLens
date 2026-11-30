from backend.tests.test_estimator import (build, make_bundle, with_house_model, card, SEATTLE, PORTLAND)
from core.imagery import NoImageryProvider


def test_rent_uses_house_record_price(package):
    bundle, table=with_house_model(make_bundle())
    est=build(bundle,NoImageryProvider(),package,house_table=table)
    result=est.estimate(47.66,-122.34,SEATTLE,'seattle',property_id='1234567890')
    rent=card(result,'rent_unfurnished')
    assert rent['amount_usd']==4500
    assert rent['basis']=='derived_house_estimate' and rent['kind']=='scenario'
    assert rent['interval'] is None
    assert card(result,'rent_furnished')['amount_usd']>4500


def test_rent_falls_back_without_building_information(package):
    est=build(make_bundle(),NoImageryProvider(),package)
    for city,metro in [(SEATTLE,'seattle'),(PORTLAND,'portland')]:
        rent=card(est.estimate(47.66,-122.34,city,metro),'rent_unfurnished')
        assert rent['amount_usd']==3000 and rent['basis']=='area_level_model'
