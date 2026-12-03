#!/usr/bin/env python3
"""Render occlusion-aware multiclass masks from the Callis SDF scene.

This offline annotation renderer uses the recorded Gazebo ground-truth camera
pose and the same source SDF/model meshes as SITL. Each visible triangle is
rendered with its configured semantic class color; depth testing resolves
occlusion. It does not use SegFormer or U-Net predictions.

Run in the host ROS Noetic Python environment with VTK 9 available.
"""
import argparse
import bisect
import hashlib
import json
import math
import re
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
import rosbag
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
from tf.transformations import euler_matrix, quaternion_matrix, quaternion_slerp


TRUTH_TOPIC = "/gazebo/link_states"
STATIC_TF_TOPIC = "/tf_static"
CAMERA_INFO_TOPIC = "/uav/rgb/camera_info"
GROUND_LINK = "callis::base_link"
BASE_FRAME = "uav/base_link"
CAMERA_LINK = "uav/rgb_camera_link"
RGB_FRAME = "uav/rgb_optical_frame"
NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
TAG = lambda name: f"{{{NS['c']}}}{name}"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pose_matrix(text):
    values = [float(x) for x in (text or "0 0 0 0 0 0").split()]
    if len(values) != 6:
        raise ValueError(f"Expected SDF 6-value pose, got {text!r}")
    matrix = euler_matrix(values[3], values[4], values[5])
    matrix[:3, 3] = values[:3]
    return matrix


def origin_or_pose(element):
    if element is None:
        return np.eye(4)
    return pose_matrix(element.findtext("pose"))


def read_camera_data(bag_path):
    truth = {}
    static = {}
    camera_info = None
    with rosbag.Bag(str(bag_path)) as bag:
        for topic, message, stamp in bag.read_messages(
                topics=[TRUTH_TOPIC, STATIC_TF_TOPIC, CAMERA_INFO_TOPIC]):
            if topic == TRUTH_TOPIC:
                try:
                    index = message.name.index(GROUND_LINK)
                except ValueError:
                    continue
                pose = message.pose[index]
                truth[stamp.to_nsec()] = (
                    np.array([pose.position.x, pose.position.y, pose.position.z]),
                    [pose.orientation.x, pose.orientation.y,
                     pose.orientation.z, pose.orientation.w],
                )
            elif topic == STATIC_TF_TOPIC:
                for transform in message.transforms:
                    parent = transform.header.frame_id.lstrip("/")
                    child = transform.child_frame_id.lstrip("/")
                    p = transform.transform.translation
                    q = transform.transform.rotation
                    matrix = quaternion_matrix([q.x, q.y, q.z, q.w])
                    matrix[:3, 3] = [p.x, p.y, p.z]
                    static[(parent, child)] = matrix
            elif topic == CAMERA_INFO_TOPIC and camera_info is None:
                if message.header.frame_id.lstrip("/") != RGB_FRAME:
                    raise ValueError(f"CameraInfo frame mismatch: {message.header.frame_id}")
                camera_info = {
                    "width": int(message.width), "height": int(message.height),
                    "K": [float(v) for v in message.K],
                    "D": [float(v) for v in message.D],
                    "frame_id": message.header.frame_id,
                }
    if not truth or not camera_info:
        raise ValueError("Bag needs Gazebo truth and CameraInfo")
    for pair in ((BASE_FRAME, CAMERA_LINK), (CAMERA_LINK, RGB_FRAME)):
        if pair not in static:
            raise ValueError(f"Missing /tf_static transform {pair[0]} -> {pair[1]}")
    if camera_info["D"] and any(abs(v) > 1e-12 for v in camera_info["D"]):
        raise ValueError("Nonzero distortion requires rectified RGB inputs")
    return truth, sorted(truth), static, camera_info


def truth_pose_at(truth, stamps, target_ns, max_gap_ns=200_000_000):
    i = bisect.bisect_left(stamps, target_ns)
    if i < len(stamps) and stamps[i] == target_ns:
        p, q = truth[target_ns]
        out = quaternion_matrix(q); out[:3, 3] = p
        return out, [target_ns, target_ns]
    if i == 0 or i == len(stamps):
        raise ValueError(f"No Gazebo truth bracket for {target_ns}")
    before, after = stamps[i-1], stamps[i]
    if after - before > max_gap_ns:
        raise ValueError(f"Gazebo truth gap {(after-before)/1e6:.1f} ms at {target_ns}")
    ratio = (target_ns-before)/(after-before)
    p0, q0 = truth[before]; p1, q1 = truth[after]
    p = (1-ratio)*p0 + ratio*p1
    q = quaternion_slerp(q0, q1, ratio)
    out = quaternion_matrix(q); out[:3, 3] = p
    return out, [before, after]


def parse_color(value):
    value = value.lstrip("#")
    return tuple(int(value[i:i+2], 16) for i in (0, 2, 4))


def asset_class(name, uri, classes):
    text = f"{name or ''} {uri or ''}".lower()
    base = Path((uri or "").replace("model://", "")).parts[0].lower() if uri else ""
    name = (name or "").lower()
    if "western_valley_sidewalk" in name or "sidewalk" in name or "sidewalk" in base:
        return classes["sidewalk"]
    if "western_valley_road" in name:
        return classes["road"]
    if "western_valley_terrain" in name:
        return classes["terrain"]
    if "western_valley_helipad" in name or "helipad" in name:
        return classes["other"]
    if base == "callis_western_valley_env":
        # Composite static environment model; semantic class is assigned per link.
        return None
    if any(token in base or re.search(rf"\b{token}", name) for token in ("oak_tree", "pine_tree", "tree_1", "tree_2")):
        return classes["vegetation"]
    if any(token in base for token in ("pickup", "hatchback", "suv", "ambulance")):
        return classes["vehicle"]
    if any(token in base for token in ("house_", "apartment", "law_office", "thrift_shop", "salon", "fast_food", "post_office", "gas_station", "osrf_first_office", "fetchit_warehouse")):
        return classes["building"]
    if "asphalt" in name or "road" in base:
        return classes["road"]
    if base == "city_terrain" or "city_terrain" in name:
        # Terrain material blend is handled per heightmap triangle.
        return None
    # The animated ocean DAE is not spatially reliable in this static mesh
    # renderer: it can cover visible heightmap terrain. Visible water is
    # corrected from the recorded RGB in correct_visible_ocean_labels.py.
    if base in ("ocean", "ground_plane") or "ground_plane" in name:
        return None
    if not text.strip():
        return None
    return classes["other"]


def resolve_model(uri, model_roots):
    if uri.startswith("model://"):
        relative = uri[len("model://"):]
        for root in model_roots:
            candidate = root / relative
            if candidate.exists():
                return candidate
    elif uri.startswith("file://"):
        candidate = Path(uri[len("file://"):])
        if candidate.exists():
            return candidate
    else:
        candidate = Path(uri)
        if candidate.exists():
            return candidate.resolve()
    return None


def _xml_num(text, expected=None):
    out = np.fromstring(text or "", sep=" ", dtype=np.float64)
    if expected is not None and len(out) != expected:
        raise ValueError(f"Expected {expected} values, got {len(out)}")
    return out


def _dae_transform(node):
    matrix = np.eye(4)
    for child in list(node):
        tag = child.tag.split("}")[-1]
        if tag == "matrix":
            transform = _xml_num(child.text, 16).reshape(4, 4)
        elif tag == "translate":
            transform = np.eye(4); transform[:3, 3] = _xml_num(child.text, 3)
        elif tag == "scale":
            transform = np.eye(4); transform[:3, :3] = np.diag(_xml_num(child.text, 3))
        elif tag == "rotate":
            axis_angle = _xml_num(child.text, 4)
            transform = euler_matrix(0.0, 0.0, 0.0)
            axis = axis_angle[:3] / max(np.linalg.norm(axis_angle[:3]), 1e-12)
            angle = math.radians(axis_angle[3])
            c, s, t = math.cos(angle), math.sin(angle), 1-math.cos(angle)
            x, y, z = axis
            transform[:3, :3] = [
                [t*x*x+c, t*x*y-s*z, t*x*z+s*y],
                [t*x*y+s*z, t*y*y+c, t*y*z-s*x],
                [t*x*z-s*y, t*y*z+s*x, t*z*z+c],
            ]
        else:
            continue
        matrix = matrix @ transform
    return matrix


def _dae_geometry_mesh(mesh_element):
    sources = {}
    for source in mesh_element.findall(TAG("source")):
        array = source.find(TAG("float_array"))
        accessor = source.find(".//" + TAG("accessor"))
        if array is None:
            continue
        stride = int(accessor.get("stride", "1")) if accessor is not None else 1
        offset = int(accessor.get("offset", "0")) if accessor is not None else 0
        values = _xml_num(array.text)
        if offset:
            values = values[offset:]
        sources["#" + source.get("id")] = (values, stride)
    vertices = {}
    for vertex in mesh_element.findall(TAG("vertices")):
        for inp in vertex.findall(TAG("input")):
            if inp.get("semantic") == "POSITION":
                vertices["#" + vertex.get("id")] = inp.get("source")
    positions_by_geom = {}
    faces_by_geom = {}
    for geom in mesh_element.findall("../" + TAG("geometry")):
        geom_mesh = geom.find(TAG("mesh"))
        if geom_mesh is None:
            continue
        sources2 = {}
        for source in geom_mesh.findall(TAG("source")):
            array = source.find(TAG("float_array")); accessor=source.find(".//"+TAG("accessor"))
            if array is None: continue
            stride=int(accessor.get("stride","1")) if accessor is not None else 1
            offset=int(accessor.get("offset","0")) if accessor is not None else 0
            values=_xml_num(array.text)
            if offset: values=values[offset:]
            sources2["#"+source.get("id")]=(values,stride)
        verts={}
        for vtx in geom_mesh.findall(TAG("vertices")):
            for inp in vtx.findall(TAG("input")):
                if inp.get("semantic")=="POSITION": verts["#"+vtx.get("id")]=inp.get("source")
        all_vertices=[]; all_faces=[]
        for primitive in list(geom_mesh):
            tag=primitive.tag.split("}")[-1]
            if tag not in ("triangles", "polylist", "trifans", "tristrips"):
                continue
            inputs=primitive.findall(TAG("input")); stride=max(int(i.get("offset","0")) for i in inputs)+1
            vertex_input=next((i for i in inputs if i.get("semantic")=="VERTEX"),None)
            position_input=vertex_input or next((i for i in inputs if i.get("semantic")=="POSITION"),None)
            if position_input is None: continue
            source_ref=position_input.get("source")
            source_ref=verts.get(source_ref,source_ref)
            if source_ref not in sources2: continue
            arr, source_stride=sources2[source_ref]
            coords=arr.reshape(-1,source_stride)[:, :3]
            p_nodes=primitive.findall(TAG("p"))
            if tag in ("triangles", "trifans", "tristrips"):
                raw=np.concatenate([_xml_num(p.text).astype(np.int64) for p in p_nodes])
                indices=raw.reshape(-1,stride)[:, int(position_input.get("offset","0"))]
                if tag=="triangles":
                    groups=indices.reshape(-1,3)
                else:
                    groups=[]
                    for start in range(0,len(indices),int(primitive.get("count",1)) if tag=="trifans" else len(indices)):
                        piece=indices[start:]
                        if len(piece)<3: continue
                        if tag=="trifans": groups.extend([[piece[0],piece[j],piece[j+1]] for j in range(1,len(piece)-1)])
                        else:
                            groups.extend([[piece[j],piece[j+1],piece[j+2]] if j%2==0 else [piece[j+1],piece[j],piece[j+2]] for j in range(len(piece)-2)])
                    groups=np.asarray(groups,dtype=np.int64)
                if len(groups):
                    offset=len(all_vertices); all_vertices.extend(coords.tolist()); all_faces.extend((groups+offset).tolist())
            elif tag=="polylist":
                raw=np.concatenate([_xml_num(p.text).astype(np.int64) for p in p_nodes])
                indices=raw.reshape(-1,stride)[:, int(position_input.get("offset","0"))]
                counts=_xml_num(primitive.findtext(TAG("vcount"))).astype(np.int64)
                cursor=0; offset=len(all_vertices); all_vertices.extend(coords.tolist())
                for count in counts:
                    polygon=indices[cursor:cursor+count]+offset;cursor+=count
                    all_faces.extend([[polygon[0],polygon[j],polygon[j+1]] for j in range(1,len(polygon)-1)])
        if all_faces:
            positions_by_geom[geom.get("id")]=np.asarray(all_vertices,dtype=np.float64)
            faces_by_geom[geom.get("id")]=np.asarray(all_faces,dtype=np.int64)
    # Walk Collada scene nodes to respect the mesh's local transforms.
    scene_id=None
    instance=mesh_element.find("../../"+TAG("scene")+"/"+TAG("instance_visual_scene"))
    if instance is not None: scene_id=(instance.get("url") or "").lstrip("#")
    visual_scenes=mesh_element.find("../../"+TAG("library_visual_scenes"))
    scene=None
    if visual_scenes is not None:
        scene=next((s for s in visual_scenes.findall(TAG("visual_scene")) if s.get("id")==scene_id),None)
    refs=[]
    def walk(node,parent):
        local=parent @ _dae_transform(node)
        for inst in node.findall(TAG("instance_geometry")):
            refs.append(((inst.get("url") or "").lstrip("#"),local.copy()))
        for child in node.findall(TAG("node")): walk(child,local)
    if scene is not None:
        for node in scene.findall(TAG("node")): walk(node,np.eye(4))
    if not refs:
        refs=[(key,np.eye(4)) for key in positions_by_geom]
    root=mesh_element
    dae_root=root
    while dae_root is not None and dae_root.tag.split("}")[-1] != "COLLADA": dae_root=dae_root.getparent() if hasattr(dae_root,"getparent") else None
    # ElementTree has no parent pointers; unit scale is provided by the caller.
    meshes=[]
    for geom_id, transform in refs:
        if geom_id in positions_by_geom:
            meshes.append((positions_by_geom[geom_id],faces_by_geom[geom_id],transform))
    return meshes


def read_dae(path):
    root=ET.parse(path).getroot()
    unit_el=root.find(TAG("asset")+"/"+TAG("unit"))
    unit=float(unit_el.get("meter","1")) if unit_el is not None else 1.0
    mesh=root.find(".//"+TAG("library_geometries")+"/"+TAG("geometry")+"/"+TAG("mesh"))
    if mesh is None: return []
    # Parser helper expects the parent tree; select all scene references and all geometries.
    geometries={}
    for ge in root.findall(".//"+TAG("library_geometries")+"/"+TAG("geometry")):
        # Construct parsed positions/faces for a single geometry via its own source tables.
        sources={}
        for source in ge.findall(".//"+TAG("source")):
            array=source.find(TAG("float_array"));accessor=source.find(".//"+TAG("accessor"))
            if array is None:continue
            stride=int(accessor.get("stride","1")) if accessor is not None else 1
            offset=int(accessor.get("offset","0")) if accessor is not None else 0
            values=_xml_num(array.text)
            if offset:values=values[offset:]
            sources["#"+source.get("id")]=(values,stride)
        vmap={}
        for v in ge.findall(".//"+TAG("vertices")):
            for inp in v.findall(TAG("input")):
                if inp.get("semantic")=="POSITION":vmap["#"+v.get("id")]=inp.get("source")
        vs=[];fs=[]
        mesh_el=ge.find(TAG("mesh"))
        for prim in list(mesh_el):
            typ=prim.tag.split("}")[-1]
            if typ not in ("triangles","polylist","trifans","tristrips"):continue
            inputs=prim.findall(TAG("input"));stride=max(int(i.get("offset","0")) for i in inputs)+1
            vi=next((i for i in inputs if i.get("semantic")=="VERTEX"),None)
            pi=vi if vi is not None else next((i for i in inputs if i.get("semantic")=="POSITION"),None)
            if pi is None:continue
            src=vmap.get(pi.get("source"),pi.get("source"))
            if src not in sources:continue
            arr,st=sources[src];coords=arr.reshape(-1,st)[:,:3]
            offset=int(pi.get("offset","0"));raw=np.concatenate([_xml_num(p.text).astype(np.int64) for p in prim.findall(TAG("p"))])
            idx=raw.reshape(-1,stride)[:,offset]
            base=len(vs);vs.extend(coords.tolist())
            if typ=="triangles":fs.extend((idx.reshape(-1,3)+base).tolist())
            elif typ=="polylist":
                counts=_xml_num(prim.findtext(TAG("vcount"))).astype(np.int64);c=0
                for n in counts:
                    q=idx[c:c+n]+base;c+=n;fs.extend([[q[0],q[j],q[j+1]] for j in range(1,len(q)-1)])
            elif typ=="trifans":fs.extend([[idx[0]+base,idx[j]+base,idx[j+1]+base] for j in range(1,len(idx)-1)])
            elif typ=="tristrips":fs.extend([[idx[j]+base,idx[j+1]+base,idx[j+2]+base] if j%2==0 else [idx[j+1]+base,idx[j]+base,idx[j+2]+base] for j in range(len(idx)-2)])
        if fs:geometries[ge.get("id")]=(np.asarray(vs,dtype=float),np.asarray(fs,dtype=np.int64))
    scene_id=(root.find("."+TAG("scene")+"/"+TAG("instance_visual_scene")).get("url").lstrip("#")
              if root.find("."+TAG("scene")+"/"+TAG("instance_visual_scene")) is not None else None)
    visual_scenes=root.find(TAG("library_visual_scenes"));scene=None
    if visual_scenes is not None:scene=next((x for x in visual_scenes.findall(TAG("visual_scene")) if x.get("id")==scene_id),None)
    refs=[]
    def mat_for(node):
        out=np.eye(4)
        for child in list(node):
            tag=child.tag.split("}")[-1]
            if tag=="matrix":t=_xml_num(child.text,16).reshape(4,4)
            elif tag=="translate":t=np.eye(4);t[:3,3]=_xml_num(child.text,3)
            elif tag=="scale":t=np.eye(4);t[:3,:3]=np.diag(_xml_num(child.text,3))
            elif tag=="rotate":
                a=_xml_num(child.text,4);axis=a[:3]/max(np.linalg.norm(a[:3]),1e-12);ang=math.radians(a[3]);c=math.cos(ang);s=math.sin(ang);u=1-c;x,y,z=axis
                t=np.eye(4);t[:3,:3]=[[c+x*x*u,x*y*u-z*s,x*z*u+y*s],[y*x*u+z*s,c+y*y*u,y*z*u-x*s],[z*x*u-y*s,z*y*u+x*s,c+z*z*u]]
            else:continue
            out=out@t
        return out
    def walk(node,parent):
        local=parent@mat_for(node)
        for inst in node.findall(TAG("instance_geometry")):
            refs.append(((inst.get("url") or "").lstrip("#"),local.copy()))
        for child in node.findall(TAG("node")):walk(child,local)
    if scene is not None:
        for node in scene.findall(TAG("node")):walk(node,np.eye(4))
    if not refs:refs=[(k,np.eye(4)) for k in geometries]
    result=[]
    unit_mat=np.diag([unit,unit,unit,1.0])
    for key,transform in refs:
        if key not in geometries:continue
        vertices,faces=geometries[key]
        hom=np.c_[vertices,np.ones(len(vertices))]
        transformed=(unit_mat@transform@hom.T).T[:,:3]
        result.append((transformed,faces))
    return result


@lru_cache(maxsize=256)
def load_mesh(path_str):
    path=Path(path_str);suffix=path.suffix.lower()
    if suffix==".dae":return read_dae(path)
    if suffix==".obj":
        vertices=[];faces=[]
        for line in path.read_text(errors="ignore").splitlines():
            if line.startswith("v "):
                vertices.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                ids=[int(x.split("/")[0]) for x in line.split()[1:]]
                ids=[x-1 if x>0 else len(vertices)+x for x in ids]
                faces.extend([[ids[0],ids[j],ids[j+1]] for j in range(1,len(ids)-1)])
        return [(np.asarray(vertices,dtype=float),np.asarray(faces,dtype=np.int64))] if faces else []
    reader={".stl":vtk.vtkSTLReader,".ply":vtk.vtkPLYReader}.get(suffix)
    if reader is None:return []
    obj=reader();obj.SetFileName(str(path));obj.Update()
    poly=vtk.vtkTriangleFilter();poly.SetInputConnection(obj.GetOutputPort());poly.Update();data=poly.GetOutput()
    points=vtk_to_numpy(data.GetPoints().GetData()).copy();cells=vtk_to_numpy(data.GetPolys().GetData()).reshape(-1,4)[:,1:].copy()
    return [(points,cells)]


def box_mesh(size):
    x,y,z=[float(v)/2 for v in size];v=np.array([[-x,-y,-z],[x,-y,-z],[x,y,-z],[-x,y,-z],[-x,-y,z],[x,-y,z],[x,y,z],[-x,y,z]],float)
    f=np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]],dtype=np.int64)
    return v,f


def plane_mesh(size,normal=(0,0,1)):
    sx,sy=[float(v)/2 for v in size]
    v=np.array([[-sx,-sy,0],[sx,-sy,0],[sx,sy,0],[-sx,sy,0]],float)
    f=np.array([[0,1,2],[0,2,3]],np.int64)
    n=np.asarray(normal,dtype=float);n=n/max(np.linalg.norm(n),1e-12)
    if not np.allclose(n,[0,0,1]):
        axis=np.cross([0,0,1],n);dot=float(np.dot([0,0,1],n))
        if np.linalg.norm(axis)>1e-9:
            axis/=np.linalg.norm(axis);angle=math.acos(max(-1,min(1,dot)));c=math.cos(angle);s=math.sin(angle);x,y,z=axis
            r=np.array([[c+x*x*(1-c),x*y*(1-c)-z*s,x*z*(1-c)+y*s],[y*x*(1-c)+z*s,c+y*y*(1-c),y*z*(1-c)-x*s],[z*x*(1-c)-y*s,z*y*(1-c)+x*s,c+z*z*(1-c)]])
            v=(r@v.T).T
    return v,f


def cylinder_mesh(radius,length,segments=16):
    v=[]
    for z in (-length/2,length/2):
        for i in range(segments):
            a=2*math.pi*i/segments;v.append([radius*math.cos(a),radius*math.sin(a),z])
    f=[]
    for i in range(segments):
        j=(i+1)%segments;f.extend([[i,j,segments+j],[i,segments+j,segments+i],[2*segments,i,j],[2*segments+1,segments+j,segments+i]])
    v.extend([[0,0,-length/2],[0,0,length/2]])
    return np.asarray(v),np.asarray(f,dtype=np.int64)


def sphere_mesh(radius,lat=12,lon=20):
    v=[[0,0,radius]]
    for i in range(1,lat):
        theta=math.pi*i/lat
        for j in range(lon):
            phi=2*math.pi*j/lon;v.append([radius*math.sin(theta)*math.cos(phi),radius*math.sin(theta)*math.sin(phi),radius*math.cos(theta)])
    bottom=len(v);v.append([0,0,-radius]);f=[]
    for j in range(lon):f.append([0,1+j,1+(j+1)%lon])
    for i in range(lat-2):
        start=1+i*lon;next_start=start+lon
        for j in range(lon):
            k=(j+1)%lon;f.extend([[start+j,next_start+j,next_start+k],[start+j,next_start+k,start+k]])
    last=1+(lat-2)*lon
    for j in range(lon):f.append([bottom,last+(j+1)%lon,last+j])
    return np.asarray(v),np.asarray(f,dtype=np.int64)


def polygon_triangles(points):
    """Ear clipping for simple 2-D polygons; returns indices into points."""
    points=np.asarray(points,dtype=float);ids=list(range(len(points)))
    area=sum(points[i,0]*points[(i+1)%len(points),1]-points[(i+1)%len(points),0]*points[i,1] for i in range(len(points)))
    if area<0:ids.reverse()
    def cross(a,b,c):return np.cross(points[b]-points[a],points[c]-points[b])
    def inside(p,a,b,c):
        s1=np.cross(points[b]-points[a],points[p]-points[a]);s2=np.cross(points[c]-points[b],points[p]-points[b]);s3=np.cross(points[a]-points[c],points[p]-points[c]);return min(s1,s2,s3)>=-1e-9
    faces=[];guard=0
    while len(ids)>3 and guard<10_000:
        guard+=1;found=False
        for j in range(len(ids)):
            a,b,c=ids[j-1],ids[j],ids[(j+1)%len(ids)]
            if cross(a,b,c)<=1e-10:continue
            if any(inside(k,a,b,c) for k in ids if k not in (a,b,c)):continue
            faces.append([a,b,c]);ids.pop(j);found=True;break
        if not found:break
    if len(ids)==3:faces.append(ids)
    return np.asarray(faces,dtype=np.int64)


def polyline_mesh(points,height):
    points=np.asarray(points,dtype=float)
    if len(points)>1 and np.linalg.norm(points[0]-points[-1])<1e-8:points=points[:-1]
    if len(points)<3:return np.empty((0,3)),np.empty((0,3),dtype=np.int64)
    bottom=np.c_[points,np.zeros(len(points))];top=np.c_[points,np.full(len(points),float(height))]
    v=np.r_[bottom,top];cap=polygon_triangles(points);n=len(points);faces=[]
    faces.extend((cap+n).tolist())
    for i in range(n):j=(i+1)%n;faces.extend([[i,j,n+j],[i,n+j,n+i]])
    return v,np.asarray(faces,dtype=np.int64)


def heightmap_mesh(heightmap, size, position):
    image=np.asarray(Image.open(heightmap).convert("L"),dtype=np.float64)
    rows,cols=image.shape;sx,sy,sz=[float(v) for v in size];px,py,pz=[float(v) for v in position]
    # SDF heightmaps are centered on <pos>; row zero corresponds to +Y.
    xs=px+(np.arange(cols)/(cols-1)-0.5)*sx
    ys=py+(0.5-np.arange(rows)/(rows-1))*sy
    zs=pz+(image/255.0)*sz
    xx,yy=np.meshgrid(xs,ys);v=np.column_stack([xx.ravel(),yy.ravel(),zs.ravel()])
    ids=np.arange(rows*cols).reshape(rows,cols);a=ids[:-1,:-1].ravel();b=ids[:-1,1:].ravel();c=ids[1:,1:].ravel();d=ids[1:,:-1].ravel()
    f=np.vstack([np.column_stack([a,b,c]),np.column_stack([a,c,d])]).astype(np.int64)
    tri_z=v[f,2].mean(axis=1)
    # city_terrain SDF blends soil/sand at low elevations into forest texture
    # above 2.5 m, with a broad transition. Preserve that transition as ignore.
    material_class=np.where(tri_z<2.5,6,np.where(tri_z>7.5,4,255)).astype(np.uint8)
    return v,f,material_class


class SceneBuilder:
    def __init__(self, world_path, roots, config):
        self.world_path=Path(world_path);self.roots=[Path(x).resolve() for x in roots]
        self.config=config
        self.ids={c["key"]:int(c["id"]) for c in config["classes"]}
        self.vertices=defaultdict(list);self.faces=defaultdict(list);self.counts=defaultdict(lambda:[0,0])
        self.skipped=[]

    def add(self,class_id,vertices,faces,transform,face_classes=None):
        if class_id is None or len(faces)==0:return
        v=np.asarray(vertices,dtype=float);f=np.asarray(faces,dtype=np.int64)
        if face_classes is None:
            transformed=(transform@np.c_[v,np.ones(len(v))].T).T[:,:3]
            offset=sum(len(x) for x in self.vertices[class_id])
            self.vertices[class_id].append(transformed);self.faces[class_id].append(f+offset)
            self.counts[class_id][0]+=len(v);self.counts[class_id][1]+=len(f)
        else:
            transformed=(transform@np.c_[v,np.ones(len(v))].T).T[:,:3]
            for cid in np.unique(face_classes):
                select=f[face_classes==cid]
                # Keep all vertices and share indices within this mesh instance.
                offset=sum(len(x) for x in self.vertices[int(cid)])
                self.vertices[int(cid)].append(transformed);self.faces[int(cid)].append(select+offset)
                self.counts[int(cid)][0]+=len(v);self.counts[int(cid)][1]+=len(select)

    def _class(self,name,uri=""):
        return asset_class(name,uri,self.ids)

    def _geometry(self,geom,class_id,transform,owner_name,owner_uri=""):
        if geom is None or len(geom)==0:return
        kind=geom[0].tag.split("}")[-1]
        data=geom[0]
        if kind=="mesh":
            uri=data.findtext("uri") or ""
            path=resolve_model(uri,self.roots)
            if path is None:self.skipped.append({"owner":owner_name,"uri":uri,"reason":"asset_not_found"});return
            try:meshes=load_mesh(str(path.resolve()))
            except Exception as exc:self.skipped.append({"owner":owner_name,"uri":uri,"reason":f"mesh_parse:{exc}"});return
            scale=_xml_num(data.findtext("scale") or "1 1 1",3);s=np.eye(4);s[:3,:3]=np.diag(scale)
            for verts,faces in meshes:self.add(class_id,verts,faces,transform@s)
        elif kind=="box":
            size=_xml_num(data.findtext("size"),3);v,f=box_mesh(size);self.add(class_id,v,f,transform)
        elif kind=="plane":
            size=_xml_num(data.findtext("size"),2);normal=_xml_num(data.findtext("normal") or "0 0 1",3);v,f=plane_mesh(size,normal);self.add(class_id,v,f,transform)
        elif kind=="cylinder":
            v,f=cylinder_mesh(float(data.findtext("radius")),float(data.findtext("length")));self.add(class_id,v,f,transform)
        elif kind=="sphere":
            v,f=sphere_mesh(float(data.findtext("radius")));self.add(class_id,v,f,transform)
        elif kind=="polyline":
            pts=[_xml_num(p.text,2) for p in data.findall("point")];v,f=polyline_mesh(pts,float(data.findtext("height") or "0"));self.add(class_id,v,f,transform)
        elif kind=="heightmap":
            uri=data.findtext("uri") or "";path=resolve_model(uri,self.roots)
            size=_xml_num(data.findtext("size"),3);pos=_xml_num(data.findtext("pos") or "0 0 0",3)
            if path is None:self.skipped.append({"owner":owner_name,"uri":uri,"reason":"heightmap_not_found"});return
            v,f,ids=heightmap_mesh(path,size,pos)
            for cid in np.unique(ids):
                self.add(int(cid),v,f[ids==cid],transform)
        else:
            self.skipped.append({"owner":owner_name,"geometry":kind,"reason":"unsupported_geometry"})

    def _model_element(self,model,parent,name_override=None,uri=""):
        name=name_override or model.get("name","model")
        base=Path(uri.replace("model://"," ").strip()).parts[0] if uri else ""
        class_name=base or name
        cid=self._class(name,uri)
        model_tf=parent@origin_or_pose(model)
        for link in model.findall("link"):
            link_tf=model_tf@origin_or_pose(link)
            link_name=link.get("name","")
            link_cid=self._class(link_name,"") if base=="callis_western_valley_env" else cid
            for visual in link.findall("visual"):
                vclass=link_cid
                visual_tf=link_tf@origin_or_pose(visual)
                geometry=visual.find("geometry")
                self._geometry(list(geometry) if geometry is not None else [],vclass,
                               visual_tf,f"{name}/{link_name}/{visual.get('name')}",uri)
        for nested in model.findall("model"):
            self._model_element(nested,model_tf)
        for include in model.findall("include"):
            self._include(include,model_tf)

    def _include(self,include,parent):
        uri=include.findtext("uri") or "";name=include.findtext("name") or uri
        model_file=resolve_model(uri,self.roots)
        if model_file is None:
            self.skipped.append({"owner":name,"uri":uri,"reason":"model_not_found"});return
        if model_file.is_dir():
            candidates=[model_file/"model.sdf"]+sorted(model_file.glob("model*.sdf"))
            model_file=next((x for x in candidates if x.exists()),None)
        if model_file is None or not model_file.exists():
            self.skipped.append({"owner":name,"uri":uri,"reason":"model_sdf_not_found"});return
        try:root=ET.parse(model_file).getroot()
        except Exception as exc:self.skipped.append({"owner":name,"uri":uri,"reason":f"model_xml:{exc}"});return
        model=root.find("model")
        if model is None:self.skipped.append({"owner":name,"uri":uri,"reason":"no_model_element"});return
        include_tf=parent@pose_matrix(include.findtext("pose"))
        self._model_element(model,include_tf,name,uri)

    def build(self):
        world=ET.parse(self.world_path).getroot().find("world")
        for item in list(world):
            tag=item.tag.split("}")[-1]
            if tag=="road":
                cid=self.ids["road"];width=float(item.findtext("width"));points=[_xml_num(p.text,3) for p in item.findall("point")]
                for a,b in zip(points,points[1:]):
                    dx,dy=b[0]-a[0],b[1]-a[1];length=math.hypot(dx,dy)
                    if length<1e-9:continue
                    nx,ny=-dy/length*width/2,dx/length*width/2
                    v=np.array([[a[0]+nx,a[1]+ny,a[2]],[b[0]+nx,b[1]+ny,b[2]],[b[0]-nx,b[1]-ny,b[2]],[a[0]-nx,a[1]-ny,a[2]]])
                    self.add(cid,v,np.array([[0,1,2],[0,2,3]]),np.eye(4))
            elif tag=="model":
                self._model_element(item,np.eye(4))
            elif tag=="include":
                self._include(item,np.eye(4))
        return self

    def vtk_actor(self,class_id,color):
        chunks_v=self.vertices[class_id];chunks_f=self.faces[class_id]
        if not chunks_f:return None
        vertices=np.concatenate(chunks_v,axis=0);faces=np.concatenate(chunks_f,axis=0)
        # Transformed Collada vertices can be strided views; VTK requires a
        # contiguous NumPy buffer even when deep-copying the data.
        points=vtk.vtkPoints();points.SetData(numpy_to_vtk(np.ascontiguousarray(vertices),deep=True))
        cells=np.empty((len(faces),4),dtype=np.int64);cells[:,0]=3;cells[:,1:]=faces
        polys=vtk.vtkCellArray();polys.SetCells(len(faces),numpy_to_vtkIdTypeArray(cells.ravel(),deep=True))
        poly=vtk.vtkPolyData();poly.SetPoints(points);poly.SetPolys(polys)
        mapper=vtk.vtkPolyDataMapper();mapper.SetInputData(poly);mapper.ScalarVisibilityOff()
        actor=vtk.vtkActor();actor.SetMapper(mapper);prop=actor.GetProperty();prop.SetColor(*(x/255.0 for x in color));prop.LightingOff();prop.SetInterpolationToFlat();prop.BackfaceCullingOff();prop.FrontfaceCullingOff()
        return actor


class Renderer:
    def __init__(self,scene,config,camera_info,far=30.0,near=0.03):
        self.config=config;self.info=camera_info;self.width=camera_info["width"];self.height=camera_info["height"]
        self.renderer=vtk.vtkRenderer();self.renderer.SetBackground(0,0,0);self.renderer.SetBackground2(0,0,0);self.renderer.SetGradientBackground(False)
        for c in config["classes"]:
            if c["id"]==0:continue
            actor=scene.vtk_actor(int(c["id"]),parse_color(c["color"]))
            if actor:self.renderer.AddActor(actor)
        # Unknown/transition terrain is rendered black but still writes depth,
        # so it occludes surfaces behind it while decoding back to ignore_id.
        actor=scene.vtk_actor(255,(0,0,0))
        if actor:self.renderer.AddActor(actor)
        self.window=vtk.vtkRenderWindow();self.window.SetOffScreenRendering(1);self.window.SetSize(self.width,self.height);self.window.SetMultiSamples(0);self.window.AddRenderer(self.renderer);self.window.SetAlphaBitPlanes(1)
        self.filter=vtk.vtkWindowToImageFilter();self.filter.SetInput(self.window);self.filter.SetInputBufferTypeToRGB();self.filter.ReadFrontBufferOff()
        self.camera=self.renderer.GetActiveCamera();self.camera.SetClippingRange(near,far);self.camera.SetViewAngle(math.degrees(2*math.atan(self.height/(2*camera_info["K"][4]))));self.camera.SetWindowCenter((camera_info["K"][2]-self.width/2)/(self.width/2),(self.height/2-camera_info["K"][5])/(self.height/2))
        self.palette=[(int(c["id"]),np.asarray(parse_color(c["color"]),dtype=np.int16)) for c in config["classes"] if int(c["id"]) not in (0,)]
    def render(self,world_from_camera):
        p=world_from_camera[:3,3];forward=world_from_camera[:3,0];up=world_from_camera[:3,2]
        self.camera.SetPosition(*p);self.camera.SetFocalPoint(*(p+forward));self.camera.SetViewUp(*up);self.renderer.ResetCameraClippingRange();self.window.Render();self.filter.Modified();self.filter.Update()
        image=vtk_to_numpy(self.filter.GetOutput().GetPointData().GetScalars()).reshape(self.height,self.width,3)[::-1].copy()
        label=np.full((self.height,self.width),255,dtype=np.uint8)
        rgb=image.astype(np.int16)
        for class_id,color in self.palette:
            distance=np.max(np.abs(rgb-color),axis=2)
            label[distance<=1]=class_id
        # Non-palette blends are anti-aliased geometry edges and remain ignore.
        return label,image


def overlay_image(rgb,label,config):
    palette={int(c["id"]):np.asarray(parse_color(c["color"]),dtype=float) for c in config["classes"]}
    out=rgb.astype(np.float32).copy()
    for cid,color in palette.items():
        m=label==cid
        out[m]=0.54*out[m]+0.46*color
    return np.clip(out,0,255).astype(np.uint8)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag",type=Path,required=True)
    parser.add_argument("--frames",type=Path,required=True)
    parser.add_argument("--world",type=Path,required=True)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--model-roots",type=Path,nargs="+",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--far-clip",type=float,default=30.0)
    parser.add_argument("--limit",type=int,help="render only the first N frames (QA/recovery aid)")
    args=parser.parse_args()
    if args.output.exists():parser.error(f"refusing to overwrite {args.output}")
    config=json.loads(args.config.read_text());frames=json.loads((args.frames/"frames.json").read_text())
    truth,truth_stamps,static,camera_info=read_camera_data(args.bag)
    if (camera_info["width"],camera_info["height"])!=(640,480):raise ValueError("Expected source RGB size 640x480")
    if args.limit is not None:
        if args.limit<1:parser.error("--limit must be positive")
        frames["frames"]=frames["frames"][:args.limit]
    start=time.perf_counter();scene=SceneBuilder(args.world,args.model_roots,config).build()
    print(f"scene built: {sum(v[1] for v in scene.counts.values()):,} triangles in {time.perf_counter()-start:.1f}s",flush=True)
    renderer=Renderer(scene,config,camera_info,args.far_clip)
    args.output.mkdir(parents=True);(args.output/"masks").mkdir();(args.output/"colors").mkdir();(args.output/"overlays").mkdir()
    trainable_ids=[int(c["id"]) for c in config["classes"] if c.get("trainable")]
    manifest={"schema_version":1,"source":"Callis SDF geometry and mesh semantic-color renderer; Gazebo truth camera poses; depth-tested visible surfaces","segformer_or_unet_used_as_labels":False,"world":str(args.world.resolve()),"world_sha256":sha256(args.world),"bag":str(args.bag.resolve()),"bag_sha256":sha256(args.bag),"frames_manifest_sha256":sha256(args.frames/"frames.json"),"camera_info":camera_info,"camera_pose_source":"/gazebo/link_states callis::base_link + /tf_static uav/base_link -> uav/rgb_camera_link","renderer":"VTK off-screen color-ID, MSAA disabled, depth buffer enabled","scene_triangle_counts":{str(k):v[1] for k,v in scene.counts.items()},"skipped_assets":scene.skipped,"frames":[]}
    for i,record in enumerate(frames["frames"]):
        stamp=int(record["rgb_stamp_ns"]);truth_pose,bracket=truth_pose_at(truth,truth_stamps,stamp)
        world_from_camera=truth_pose@static[(BASE_FRAME,CAMERA_LINK)]
        labels,color_image=renderer.render(world_from_camera)
        rgb_path=args.frames/record["image"]
        with Image.open(rgb_path) as image:rgb=np.asarray(image.convert("RGB"))
        name=f"{int(record['index']):06d}"
        label_path=args.output/"masks"/f"{name}.png";color_path=args.output/"colors"/f"{name}.png";overlay_path=args.output/"overlays"/f"{name}.jpg"
        Image.fromarray(labels,mode="L").save(label_path)
        Image.fromarray(color_image,mode="RGB").save(color_path)
        Image.fromarray(overlay_image(rgb,labels,config),mode="RGB").save(overlay_path,quality=94)
        values,counts=np.unique(labels,return_counts=True)
        class_pixels={str(int(v)):int(n) for v,n in zip(values,counts)}
        row={"index":int(record["index"]),"rgb_stamp_ns":stamp,"source_image":str(rgb_path.resolve()),"source_image_sha256":sha256(rgb_path),"mask":f"masks/{name}.png","mask_sha256":sha256(label_path),"color_id_render":f"colors/{name}.png","overlay":f"overlays/{name}.jpg","class_pixels":class_pixels,"truth_bracket_ns":bracket,"truth_gap_ms":(bracket[1]-bracket[0])/1e6}
        manifest["frames"].append(row)
        print(f"[{i+1}/{len(frames['frames'])}] frame={record['index']} classes="+",".join(f"{k}:{v}" for k,v in class_pixels.items()),flush=True)
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    totals=defaultdict(int)
    for row in manifest["frames"]:
        for cid,count in row["class_pixels"].items():totals[int(cid)]+=count
    report={"frames":len(manifest["frames"]),"class_pixel_totals":{str(k):v for k,v in sorted(totals.items())},"class_pixel_fractions":{str(k):v/sum(totals.values()) for k,v in sorted(totals.items())},"output":str(args.output.resolve())}
    (args.output/"class_stats.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":main()
