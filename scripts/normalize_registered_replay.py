#!/usr/bin/env python3
import argparse, bisect, copy, json
from pathlib import Path
import rosbag, rospy

def nearest_monotonic(stamps, target, start):
    i=bisect.bisect_left(stamps, target, lo=start)
    cand=[]
    if i < len(stamps): cand.append(i)
    if i-1 >= start: cand.append(i-1)
    if not cand: return None
    return min(cand, key=lambda j:(abs(stamps[j]-target), stamps[j], j))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--image-offset', type=float, default=0.1)
    ap.add_argument('--max-gap', type=float, default=0.03)
    args=ap.parse_args()
    src=Path(args.input); dst=Path(args.output)
    if dst.exists(): raise SystemExit(f'Refusing overwrite: {dst}')
    images=[]; clouds=[]; odoms=[]
    with rosbag.Bag(str(src),'r') as bag:
        for topic,msg,_ in bag.read_messages(topics=['/left_camera/image','/cloud_registered_vio','/aft_mapped_to_init_vio']):
            stamp=msg.header.stamp.to_sec()
            if topic=='/left_camera/image': images.append((stamp,msg))
            elif topic=='/cloud_registered_vio': clouds.append((stamp,msg))
            else: odoms.append((stamp,msg))
    images.sort(key=lambda x:x[0]); clouds.sort(key=lambda x:x[0]); odoms.sort(key=lambda x:x[0])
    cs=[x[0] for x in clouds]; os_=[x[0] for x in odoms]
    ci=oi=0; matched=[]; max_c=max_o=max_co=0.0
    dst.parent.mkdir(parents=True,exist_ok=True)
    with rosbag.Bag(str(dst),'w') as out:
        for raw_i,img in images:
            target=raw_i+args.image_offset
            cidx=nearest_monotonic(cs,target,ci); oidx=nearest_monotonic(os_,target,oi)
            if cidx is None or oidx is None: continue
            cg=abs(cs[cidx]-target); og=abs(os_[oidx]-target); cog=abs(cs[cidx]-os_[oidx])
            if max(cg,og,cog) > args.max_gap: continue
            cloud=copy.deepcopy(clouds[cidx][1]); odom=copy.deepcopy(odoms[oidx][1]); image=copy.deepcopy(img)
            # Normalize all headers to one exact deterministic tuple timestamp.
            t=rospy.Time.from_sec(target)
            image.header.stamp=t; cloud.header.stamp=t; odom.header.stamp=t
            out.write('/rmgs_replay/image', image, t)
            out.write('/rmgs_replay/cloud', cloud, t+rospy.Duration.from_sec(1e-6))
            out.write('/rmgs_replay/odom', odom, t+rospy.Duration.from_sec(2e-6))
            matched.append((target,cidx,oidx,cg,og,cog))
            ci=cidx+1; oi=oidx+1
            max_c=max(max_c,cg); max_o=max(max_o,og); max_co=max(max_co,cog)
    manifest={
      'input':str(src),'output':str(dst),'images':len(images),'clouds':len(clouds),'odoms':len(odoms),
      'matched_tuples':len(matched),'image_offset':args.image_offset,'max_gap':args.max_gap,
      'maximum_image_cloud_gap':max_c,'maximum_image_odom_gap':max_o,'maximum_cloud_odom_gap':max_co,
      'first_tuple_stamp':matched[0][0] if matched else None,'last_tuple_stamp':matched[-1][0] if matched else None}
    dst.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))
if __name__=='__main__': main()
