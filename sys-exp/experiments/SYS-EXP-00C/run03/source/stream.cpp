// Host verifier. The only persistent endpoint storage is the caller's exact SRAM.
// GPU/PU data are reproducible 64-bit test tags, regenerated at each source/sink.
// Header fields and producer writebacks are validated at the consumer.
#include <cstdint>
#include <cstring>
using U=uint32_t;
using W=uint64_t;
static W word(U id,U offset,U dir){
    return W(id)*0x9e3779b185ebca87ULL ^ (W(offset)*0x101010101ULL+dir);
}
static void store(unsigned char *p,U id,U off,U bytes,U dir){
    for(U i=0;i<bytes;i+=8){auto x=word(id,off+i,dir);memcpy(p+i,&x,8);}
}
static bool verify(const unsigned char *p,U id,U off,U bytes,U dir){
    for(U i=0;i<bytes;i+=8){W x;memcpy(&x,p+i,8);if(x!=word(id,off+i,dir))return false;}
    return true;
}
extern "C" int replay(unsigned char *rx, U cap, const unsigned char *desc,U n,U dst){
    U a=cap==16384?4096:16384,b=a==4096?8192:16384;
    if(a+b+4096!=cap||(n!=a&&!(a==16384&&n==10240)))return -1;
    auto tx=rx+a,ctl=tx+b,header=ctl+64,stage=ctl+192,latch=ctl+704;
    U id;memcpy(&id,desc,4);
    U rx_received=0,tx_valid=0,wire=0;
    auto msg=[&](U dir,U off){
        U h[4]={id,dir,off,512};memcpy(header,h,16);
        if(off<2048&&dir<2)memcpy(header+16,desc+off/32,16);
        else memset(header+16,0,16);
        ++wire;
    };
    for(U off=0;off<n;off+=512){
        msg(a==4096?0:1,off);U h[4];memcpy(h,header,16);
        if(h[0]!=id||h[2]!=rx_received||h[3]!=512)return -2;
        if(off<2048)memcpy(ctl+off/32,header+16,16);
        store(stage,id,off,512,0);memcpy(rx+rx_received,stage,512);rx_received+=512;
    }
    if(rx_received!=n||memcmp(ctl,desc,64)||!verify(rx,id,0,n,0))return -3;
    U destination;memcpy(&destination,ctl+48,4);
    if(destination!=dst)return -4;
    if(n==16384)return wire;
    U seg=b/32;
    for(U i=0;i<32;++i){
        U off=seg*i;
        if(tx_valid&(1u<<i))return -5;
        // Layout B producer order is local tile then worker. Destination
        // is dense FP32 channel order. Four 64B writes on the same port.
        if(a==4096){
            for(U j=0;j<4;++j)store(latch+64*j,id,2048*j+i*64,64,1);
            for(U j=0;j<4;++j){
                U dest=2048*j+i*64;
                memcpy(tx+dest,latch+64*j,64);
                if(!verify(tx+dest,id,dest,64,1))return -6;
            }
        }else{
            store(latch,id,off,seg,1);memcpy(tx+off,latch,seg);
            if(!verify(tx+off,id,off,seg,1))return -6;
        }
        tx_valid|=1u<<i; // original output ACK
    }
    if(tx_valid!=UINT32_MAX)return -7;
    for(U off=0;off<b;off+=512){
        msg(a==4096?2:3,off);memcpy(stage,tx+off,512);
        if(!verify(stage,id,off,512,1))return -8;
    }
    return wire;
}
