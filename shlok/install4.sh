set -ex
source ~/vla-rl-dishwasher/env.sh
cd $P/repo
yes y | python robocasa/robocasa/scripts/download_kitchen_assets.py --type tex fixtures_lw objs_objaverse objs_lw
find robocasa/robocasa/models/assets -name "*.zip" -delete
du -sh robocasa/robocasa/models/assets
echo INSTALL4_DONE
