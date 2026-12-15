"""Prospective Sphere endpoint checks using existing CPU geometry evidence."""
import math

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.stats import beta

from infrastructure.signatures import require


def shell(vertices, faces, topology, padding):
    """Bound radial support and determine whether the origin is enclosed."""
    tri=vertices[faces].astype(np.float64)
    radii=np.linalg.norm(tri,axis=-1)
    longest=np.linalg.norm(tri-np.roll(tri,1,axis=1),axis=2).max(axis=1)
    lo=max(0.,float(np.min(radii.max(axis=1)-longest))-padding)
    hi=float(radii.max())+padding
    closed=not any(topology[k] for k in ('open_boundary_edges','nonmanifold_edges',
                                        'inconsistent_two_face_edges','self_edges'))
    winding=None
    if closed and lo>padding:
        a,b,c=tri.transpose(1,0,2)
        lengths=radii
        numerator=np.einsum('ij,ij->i',a,np.cross(b,c))
        denominator=lengths.prod(axis=1)
        for i in range(3):
            denominator+=np.einsum('ij,ij->i',tri[:,i],tri[:,(i+1)%3])*lengths[:,(i+2)%3]
        winding=float((2*np.arctan2(numerator,denominator)).sum()/(4*np.pi))
    enclosed=winding is not None and abs(winding-round(winding))<1e-5 and abs(round(winding))>=1
    return dict(lower=lo,upper=hi,closed=closed,winding_about_origin=winding,encloses_origin=enclosed)


def distance_range(source, target, target_vertex, padding):
    """All source points lie in their shell, including interiors of long triangles.

    An enclosed target intersects every outward radial ray. Otherwise use a
    triangle vertex as an explicit target witness and the triangle inequality.
    """
    fallback=source['upper']+float(np.linalg.norm(target_vertex))+padding
    if not target['encloses_origin']:
        return fallback,'target_vertex'
    radial=max(source['upper']-target['lower'],target['upper']-source['lower'])+padding
    return (radial,'enclosed_radial_shell') if radial<fallback else (fallback,'target_vertex')


def outward_signs(vertices, triangles, components, field, policy):
    """Choose outward face polarity per component from the archived raw SDF.

    Positive SDF lies outside. Probe both sides of each triangle centroid, in
    supported grid cells only. Ambiguity remains explicit in the normal metric.
    """
    xyz=vertices[triangles].astype(np.float64)
    cross=np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0])
    doubled=np.linalg.norm(cross,axis=1)
    require((doubled>0).all(),'Zero-area triangles must be accounted for first')
    center=xyz.mean(axis=1)
    offset=cross/doubled[:,None]*policy['orientation_offset']
    plus,minus=center+offset,center-offset
    # The trilinear stencil must remain in the supported unit sphere. Use the
    # maximum distance to a grid corner as a conservative exclusion margin.
    h=2/(field.shape[0]-1)
    eligible=(np.linalg.norm(plus,axis=1)<1-np.sqrt(3)*h)&(np.linalg.norm(minus,axis=1)<1-np.sqrt(3)*h)
    difference=np.zeros(len(center))
    grid_scale=(field.shape[0]-1)/2
    difference[eligible]=(map_coordinates(field,((plus[eligible]+1)*grid_scale).T,order=1,prefilter=False)
                         -map_coordinates(field,((minus[eligible]+1)*grid_scale).T,order=1,prefilter=False))
    area=np.bincount(components,weights=doubled)
    positive=np.bincount(components,weights=doubled*(difference>policy['orientation_sdf_deadband']),minlength=len(area))/area
    negative=np.bincount(components,weights=doubled*(difference<-policy['orientation_sdf_deadband']),minlength=len(area))/area
    signs=np.where(positive>=policy['min_orientation_area_fraction'],1,
                   np.where(negative>=policy['min_orientation_area_fraction'],-1,0)).astype(np.int8)
    return signs[components],dict(component_positive_area_fraction=positive.tolist(),
            component_negative_area_fraction=negative.tolist(),component_signs=signs.tolist(),
            ineligible_faces=int((~eligible).sum()),undefined_faces=int((signs[components]==0).sum()))


def distance_probe(points, estimated, target_vertices, target_faces, cap, tolerance):
    """Check the FP32 BVH index and distances against fixed brute-force FP64 probes."""
    from trimesh.triangles import closest_point

    probes=np.linspace(0,len(points)-1,cap,dtype=int)
    xyz=target_vertices[target_faces].astype(np.float64)
    discrepancy=[]
    for i in probes:
        point=points[i]
        independent=math.inf
        for start in range(0,len(xyz),32768):
            triangles=xyz[start:start+32768]
            query=np.broadcast_to(point,(len(triangles),3)).copy()
            nearest=closest_point(triangles,query)
            require(np.isfinite(nearest).all(),'Nonfinite FP64 nearest-triangle probe')
            independent=min(independent,float(np.linalg.norm(nearest-query,axis=1).min()))
        discrepancy.append(abs(float(estimated[i])-independent))
    require(max(discrepancy)<=tolerance,'Sphere nearest-triangle numeric check failed')
    return dict(probes=len(probes),triangle_tests=len(xyz)*len(probes),
                maximum_absolute_difference=max(discrepancy),tolerance=tolerance)


def localized_decision(isotropic, anisotropic, policy):
    """A one-sided exact lower bound for the excess affected-area fraction."""
    ii,aa=(row['extent']['all'] for row in (isotropic,anisotropic))
    tail=policy['local_family_alpha']/2
    ai,an=aa['count'],aa['support']
    ii_count,inn=ii['count'],ii['support']
    lower=float(beta.ppf(tail,ai,an-ai+1)) if ai else 0.
    upper=float(beta.ppf(1-tail,ii_count+1,inn-ii_count)) if ii_count<inn else 1.
    visible_lower=anisotropic['lower_fitting_visible_dent_count']
    area_affirmed=lower-upper>policy['area_margin']
    corroborates_location=ai>0 and visible_lower>ai/2
    return dict(affected_I=ii_count/inn,affected_A=ai/an,delta=ai/an-ii_count/inn,
                lower_bound=lower-upper,practical_area_margin=policy['area_margin'],
                lower_A=lower,upper_I=upper,area_affirmed=area_affirmed,
                lower_fitting_visible_count=visible_lower,
                corroborates_location=corroborates_location,
                passed=area_affirmed and corroborates_location)
