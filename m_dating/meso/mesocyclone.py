from datetime import datetime
from typing import cast
import numpy
import pandas

from m_dating.config.meso import MesoObjectSettings, MesoDetectionSettings
from m_dating.data.shear_group import ShearGroup, ShearGroupPool
from m_dating.data.mesocyclone import MesoObject, MesoGeometry
from m_dating.data.rotation import RotationType
from m_dating.meso.utils import threshold_for_ranges


def _rotation_is_confirmed(meso_candidate_df: pandas.DataFrame, detection_settings: MesoDetectionSettings) -> bool:

    if len(meso_candidate_df) == 0:
        return False

    # Second radar criterion
    if (detection_settings.second_radar_criterion.near
            and (meso_candidate_df.range.min() <= detection_settings.second_radar_criterion.range_near)
            and len(meso_candidate_df.radar_name.unique()) == 1):
        return False

    # Vertical depth criterion
    vertical_depth = meso_candidate_df.z.max() - meso_candidate_df.z.min()
    if not vertical_depth >= threshold_for_ranges(meso_candidate_df.range.min(),
                                                  detection_settings.vertical_size_threshold):
        return False

    return True


def _build_meso_object(meso_object_shear_group_pool: ShearGroupPool,
                       meso_object_settings: MesoObjectSettings) -> MesoObject:

    _df = meso_object_shear_group_pool.df

    assert _df["timestamp"].nunique() == 1, "Multiple timestamps in meso object"
    assert _df["cell_id"].nunique() == 1, "Multiple cell IDs in meso object "
    assert _df["rotation_type"].nunique() == 1, "Multiple rotation types in meso object"

    timestamp = _df.timestamp.iloc[0]
    cell_id = _df.cell_id.iloc[0]
    rotation_type = _df.rotation_type.iloc[0]

    x = numpy.average(_df.x, weights=_df.area)
    y = numpy.average(_df.y, weights=_df.area)
    zmin = _df.z.min()
    zmax = _df.z.max()
    vertical_depth = zmax - zmin
    range_min = _df.range.min()
    range_max = _df.range.max()
    area = numpy.quantile(_df.area, meso_object_settings.shear_group_quantile)
    rotation_patch_diameter = numpy.quantile(_df.rotation_patch_diameter, meso_object_settings.shear_group_quantile)

    rotational_velocity = numpy.quantile(_df.rotational_velocity, meso_object_settings.shear_group_quantile)
    vorticity = numpy.quantile(_df.vorticity, meso_object_settings.shear_group_quantile)
    radars = list(_df.radar_name.unique())
    n_radars = len(radars)

    meso_object_shear_groups = meso_object_shear_group_pool.to_shear_group_essentials()
    n_groups = len(meso_object_shear_groups)

    meso_geometry = MesoGeometry(x=x,
                                 y=y,
                                 zmin=zmin,
                                 zmax=zmax,
                                 vertical_depth=vertical_depth,
                                 area=area,
                                 rotation_patch_diameter=rotation_patch_diameter)

    return MesoObject(timestamp=timestamp,
                      cell_id=cell_id,
                      rotation_type=rotation_type,
                      rotational_velocity=rotational_velocity,
                      vorticity=vorticity,
                      geometry=meso_geometry,
                      radars=radars,
                      n_radars=n_radars,
                      n_groups=n_groups,
                      range_min=range_min,
                      range_max=range_max,
                      shear_groups=meso_object_shear_groups)


def extract_meso_objects(shear_group_pool: ShearGroupPool, detection_settings: MesoDetectionSettings,
                         meso_object_settings: MesoObjectSettings) -> list[MesoObject]:

    _pool_df = shear_group_pool.df

    meso_object_list = []
    for (timestamp, cell_id,
         rotation_type), meso_candidate_df in _pool_df.groupby(["timestamp", "cell_id", "rotation_type"]):

        if not _rotation_is_confirmed(meso_candidate_df, detection_settings):
            continue

        meso_object_shear_group_pool = ShearGroupPool(meso_candidate_df)
        meso_object_list.append(_build_meso_object(meso_object_shear_group_pool, meso_object_settings))

    return meso_object_list
