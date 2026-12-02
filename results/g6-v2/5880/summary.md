| 变体 | 做法 | 指令 | 稳态首 token 中位数（ms） | 范围 | 第一个 | 正确 | 每请求前缀命中 token | 会话（失败） |
|---|---|---|---|---|---|---|---|---|
| M* BAGEL | 聊天接口，指令每次重发（在前） | short | 336 | 298–353 | 313 | 63/63 | 0 | 3（0） |
| M* BAGEL | 聊天接口，指令每次重发（在前） | long | 344 | 309–371 | 338 | 63/63 | 768 | 3（0） |
| M* BAGEL | 聊天接口，指令每次重发（在前） | xlong | 364 | 332–395 | 353 | 63/63 | 3072 | 3（0） |
| M* BAGEL | C7 /v1/video/stream（指令只发一次） | short | 338 | 309–356 | 327 | 63/63 | 0 | 3（0） |
| M* BAGEL | C7 /v1/video/stream（指令只发一次） | long | 347 | 312–370 | 335 | 63/63 | 768 | 3（0） |
| M* BAGEL | C7 /v1/video/stream（指令只发一次） | xlong | 368 | 334–392 | 353 | 63/63 | 3072 | 3（0） |
| M* BAGEL 2 帧 | C7 /v1/video/stream（指令只发一次） | short | 626 | 592–651 | 614 | 60/60 | 0 | 3（0） |
| M* BAGEL 2 帧 | C7 /v1/video/stream（指令只发一次） | long | 639 | 610–667 | 622 | 60/60 | 768 | 3（0） |
| M* BAGEL 2 帧 | C7 /v1/video/stream（指令只发一次） | xlong | 668 | 646–695 | 659 | 60/60 | 3072 | 3（0） |
| M* BAGEL 2 帧 | C7 /v1/video/stream + 预热 | short | 359 | 312–591 | 358 | 60/60 | 1792 | 3（0） |
| M* BAGEL 2 帧 | C7 /v1/video/stream + 预热 | long | 381 | 353–408 | 379 | 60/60 | 3366 | 3（0） |
| M* BAGEL 2 帧 | C7 /v1/video/stream + 预热 | xlong | 404 | 365–427 | 399 | 60/60 | 8090 | 3（0） |
| M* C7 a | C7 /v1/video/stream（指令只发一次） | short | 235 | 218–255 | 229 | 60/60 | 0 | 3（0） |
| M* C7 a | C7 /v1/video/stream（指令只发一次） | long | 245 | 229–251 | 244 | 60/60 | 768 | 3（0） |
| M* C7 a | C7 /v1/video/stream（指令只发一次） | xlong | 253 | 237–269 | 254 | 60/60 | 3072 | 3（0） |
| M* C7 a | C7 /v1/video/stream + 预热 | short | 216 | 198–234 | 211 | 60/60 | 256 | 3（0） |
| M* C7 a | C7 /v1/video/stream + 预热 | long | 220 | 201–233 | 226 | 60/60 | 1830 | 3（0） |
| M* C7 a | C7 /v1/video/stream + 预热 | xlong | 226 | 210–238 | 235 | 60/60 | 6682 | 3（0） |
| M* C7 a0 | C7 /v1/video/stream（指令只发一次） | short | 278 | 257–292 | 280 | 60/60 | 0 | 3（0） |
| M* C7 a0 | C7 /v1/video/stream（指令只发一次） | long | 291 | 274–306 | 288 | 60/60 | 768 | 3（0） |
| M* C7 a0 | C7 /v1/video/stream（指令只发一次） | xlong | 298 | 285–308 | 297 | 60/60 | 3072 | 3（0） |
| M* C7 a0 | C7 /v1/video/stream + 预热 | short | 239 | 225–258 | 229 | 60/60 | 256 | 3（0） |
| M* C7 a0 | C7 /v1/video/stream + 预热 | long | 243 | 233–266 | 244 | 60/60 | 1830 | 3（0） |
| M* C7 a0 | C7 /v1/video/stream + 预热 | xlong | 251 | 235–263 | 253 | 60/60 | 6682 | 3（0） |
| M* C7 b | C7 /v1/video/stream（指令只发一次） | short | 244 | 226–305 | 265 | 60/60 | 0 | 3（0） |
| M* C7 b | C7 /v1/video/stream（指令只发一次） | long | 252 | 230–279 | 270 | 60/60 | 768 | 3（0） |
| M* C7 b | C7 /v1/video/stream（指令只发一次） | xlong | 256 | 236–275 | 278 | 60/60 | 3072 | 3（0） |
| M* C7 b | C7 /v1/video/stream + 预热 | short | 191 | 171–232 | 187 | 60/60 | 256 | 3（0） |
| M* C7 b | C7 /v1/video/stream + 预热 | long | 196 | 176–215 | 202 | 60/60 | 1830 | 3（0） |
| M* C7 b | C7 /v1/video/stream + 预热 | xlong | 199 | 188–215 | 204 | 60/60 | 6682 | 3（0） |
| M* C7 c | C7 /v1/video/stream（指令只发一次） | short | 180 | 155–194 | 186 | 60/60 | 0 | 3（0） |
| M* C7 c | C7 /v1/video/stream（指令只发一次） | long | 180 | 160–198 | 198 | 60/60 | 768 | 3（0） |
| M* C7 c | C7 /v1/video/stream（指令只发一次） | xlong | 182 | 165–198 | 191 | 60/60 | 3072 | 3（0） |
| M* C7 c | C7 /v1/video/stream + 预热 | short | 135 | 123–152 | 141 | 60/60 | 256 | 3（0） |
| M* C7 c | C7 /v1/video/stream + 预热 | long | 137 | 116–148 | 138 | 60/60 | 1830 | 3（0） |
| M* C7 c | C7 /v1/video/stream + 预热 | xlong | 138 | 122–180 | 139 | 60/60 | 6682 | 3（0） |
| M* C7 d | C7 /v1/video/stream（指令只发一次） | short | 194 | 174–253 | 206 | 60/60 | 0 | 3（0） |
| M* C7 d | C7 /v1/video/stream（指令只发一次） | long | 191 | 171–271 | 200 | 60/60 | 768 | 3（0） |
| M* C7 d | C7 /v1/video/stream（指令只发一次） | xlong | 199 | 178–223 | 202 | 60/60 | 3072 | 3（0） |
| M* C7 d | C7 /v1/video/stream + 预热 | short | 137 | 124–209 | 140 | 60/60 | 256 | 3（0） |
| M* C7 d | C7 /v1/video/stream + 预热 | long | 137 | 127–185 | 142 | 60/60 | 1830 | 3（0） |
| M* C7 d | C7 /v1/video/stream + 预热 | xlong | 142 | 122–158 | 139 | 60/60 | 6682 | 3（0） |
| M* C7 native | C7 /v1/video/stream（指令只发一次） | short | 279 | 258–296 | 280 | 60/60 | 0 | 3（0） |
| M* C7 native | C7 /v1/video/stream + 预热 | short | 238 | 223–253 | 237 | 60/60 | 256 | 3（0） |
| M* v2 | C7 /v1/video/stream（指令只发一次） | short | 173 | 157–191 | 194 | 60/60 | 0 | 3（0） |
| M* v2 | C7 /v1/video/stream（指令只发一次） | long | 172 | 157–197 | 191 | 60/60 | 768 | 3（0） |
| M* v2 | C7 /v1/video/stream（指令只发一次） | xlong | 178 | 163–194 | 192 | 60/60 | 3072 | 3（0） |
| M* v2 | C7 /v1/video/stream + 预热 | short | 133 | 117–147 | 136 | 60/60 | 256 | 3（0） |
| M* v2 | C7 /v1/video/stream + 预热 | long | 131 | 111–178 | 126 | 60/60 | 1830 | 3（0） |
| M* v2 | C7 /v1/video/stream + 预热 | xlong | 137 | 124–153 | 137 | 60/60 | 6682 | 3（0） |
| vllm-omni | 聊天接口，指令每次重发（在前） | short | 153 | 142–169 | 232 | 60/60 | 0 | 3（0） |
| vllm-omni | 聊天接口，指令每次重发（在前） | long | 158 | 139–179 | 238 | 60/60 | 768 | 3（0） |
| vllm-omni | 聊天接口，指令每次重发（在前） | xlong | 171 | 143–199 | 254 | 60/60 | 3136 | 3（0） |
| vllm-omni | 聊天接口，指令每次重发（在后） | short | 152 | 132–166 | 206 | 57/60 | 0 | 3（0） |
| vllm-omni | 聊天接口，指令每次重发（在后） | long | 186 | 169–197 | 245 | 60/60 | 0 | 3（0） |
| vllm-omni | 聊天接口，指令每次重发（在后） | xlong | 317 | 301–333 | 384 | 60/60 | 0 | 3（0） |
| vllm-omni | /v1/realtime（指令只发一次） | short | 204 | 173–232 | 278 | 60/60 | 0 | 3（0） |
| vllm-omni | /v1/realtime（指令只发一次） | long | 208 | 164–230 | 237 | 60/60 | 768 | 3（0） |
| vllm-omni | /v1/realtime（指令只发一次） | xlong | 221 | 181–248 | 285 | 60/60 | 3136 | 3（0） |
| vllm-omni | /v1/video/chat/stream（指令只发一次，服务端预热） | short | 124 | 113–135 | 117 | 60/60 | 80 | 3（0） |
| vllm-omni | /v1/video/chat/stream（指令只发一次，服务端预热） | long | 121 | 102–138 | 137 | 60/60 | 2602 | 3（0） |
| vllm-omni | /v1/video/chat/stream（指令只发一次，服务端预热） | xlong | 139 | 118–159 | 140 | 60/60 | 9645 | 3（0） |
| vllm-omni BAGEL | 聊天接口，指令每次重发（在前） | short | 331 | 296–349 | 318 | 63/63 | 0 | 3（0） |
| vllm-omni BAGEL | 聊天接口，指令每次重发（在前） | long | 363 | 333–377 | 350 | 63/63 | 768 | 3（0） |
| vllm-omni BAGEL | 聊天接口，指令每次重发（在前） | xlong | 401 | 373–426 | 389 | 63/63 | 3136 | 3（0） |
| vllm-omni BAGEL | /v1/realtime（指令只发一次） | short | 377 | 348–406 | 369 | 63/63 | 0 | 3（0） |
| vllm-omni BAGEL | /v1/realtime（指令只发一次） | long | 409 | 366–432 | 416 | 63/63 | 768 | 3（0） |
| vllm-omni BAGEL | /v1/realtime（指令只发一次） | xlong | 452 | 399–473 | 463 | 63/63 | 3136 | 3（0） |
| vllm-omni BAGEL | /v1/video/chat/stream（指令只发一次，服务端预热） | short | 339 | 310–361 | 328 | 63/63 | 88 | 3（0） |
| vllm-omni BAGEL | /v1/video/chat/stream（指令只发一次，服务端预热） | long | 366 | 334–384 | 342 | 62/63 | 1624 | 3（0） |
| vllm-omni BAGEL | /v1/video/chat/stream（指令只发一次，服务端预热） | xlong | 404 | 366–436 | 384 | 60/63 | 6443 | 3（0） |
| vllm-omni BAGEL 2 帧（V2） | 聊天接口，指令每次重发（在前） | short | 695 | 665–729 | – | 31/57 | 0 | 3（3） |
| vllm-omni BAGEL 2 帧（V2） | 聊天接口，指令每次重发（在前） | long | 735 | 706–753 | – | 55/57 | 730 | 3（3） |
| vllm-omni BAGEL 2 帧（V2） | 聊天接口，指令每次重发（在前） | xlong | 814 | 788–834 | – | 41/57 | 2979 | 3（3） |
| vllm-omni BAGEL 2 帧（V2） | /v1/realtime（指令只发一次） | short | 750 | 693–775 | – | 27/57 | 0 | 3（3） |
| vllm-omni BAGEL 2 帧（V2） | /v1/realtime（指令只发一次） | long | 810 | 783–967 | – | 55/57 | 730 | 3（3） |
| vllm-omni BAGEL 2 帧（V2） | /v1/realtime（指令只发一次） | xlong | 892 | 846–1388 | – | 45/57 | 2979 | 3（3） |
| vllm-omni BAGEL 2 帧（V2） | /v1/video/chat/stream（指令只发一次，服务端预热） | short | 1195 | 677–1223 | 660 | 57/60 | 454 | 3（0） |
| vllm-omni BAGEL 2 帧（V2） | /v1/video/chat/stream（指令只发一次，服务端预热） | long | 1274 | 720–1366 | 722 | 56/60 | 2656 | 3（0） |
| vllm-omni BAGEL 2 帧（V2） | /v1/video/chat/stream（指令只发一次，服务端预热） | xlong | 1429 | 799–1526 | 909 | 27/60 | 8291 | 3（0） |
