/*
 Mywatershed Cuda
 Copyright Spatial Reasoning Group,
 Department of Computer Science, University of Oxford, 2017.
 All rights reserved.
*/

using namespace std;


////////////////////////////////////////////////////////////////////////
// define kernel block size
////////////////////////////////////////////////////////////////////////

#define BLOCK_X 16
#define BLOCK_Y 16
#define BLOCK_EX (BLOCK_X+2)
#define BLOCK_EY (BLOCK_Y+2)
#define BLOCK ((BLOCK_EX)*(BLOCK_EY))


__device__ bool change = false;


__device__ unsigned Find(const int *s_buf, unsigned n) {
	while (s_buf[n] != n) {
		n = s_buf[n];
	}
	return n;
}

// Merges the UFTrees of a and b, linking one root to the other
__device__ void Union(int *s_buf, unsigned a, unsigned b) {

	bool done;

	do {

		a = Find(s_buf, a);
		b = Find(s_buf, b);

		if (a < b) {
			int old = atomicMin(s_buf + b, a);
			done = (old == b);
			b = old;
		}
		else if (b < a) {
			int old = atomicMin(s_buf + a, b);
			done = (old == a);
			a = old;
		}
		else {
			done = true;
		}

	} while (!done);

}

__global__ void initialise_state(int NX, int NY,
					const unsigned char *d_array,
									int *d_label,
									int *d_state)
{
	// pixel has lower neighbour - 0, is local minimum - 1,
	// some neighbours equal and some higher - 2 or 3
	int i, j, ind,
		min, state,
		nind[4];
	unsigned char minarray;
	bool ncond[4];

	// define global indices
	i = threadIdx.x + blockIdx.x*blockDim.x;
	j = threadIdx.y + blockIdx.y*blockDim.y;

	if (i < NX && j < NY) // && i >= 0 && j >= 0
	{
		ind = i + j*NX;

		// initialise neighbour indices and conditions
		nind[0] = ind - NX;	ncond[0] = j > 0;
		nind[1] = ind - 1;	ncond[1] = i > 0;
		nind[2] = ind + 1;	ncond[2] = i + 1 < NX;
		nind[3] = ind + NX;	ncond[3] = j + 1 < NY;

		// define initial state
		minarray = d_array[ind];
		min = ind;
		state = 1; // assume local minimum

		for (int n = 0; n < 4; ++n)
			if (ncond[n] && d_array[nind[n]] <= minarray)
			{
				minarray = d_array[nind[n]];
				min = nind[n];
			}
		if (minarray < d_array[ind]) // lower neighbour
			state = 0;
		else if (min > ind) // equal neighbour with larger index, no lower neighbour
			state = 2;
		else if (min < ind) // equal neighbour with smaller index, no lower neighbour
		{
			state = 3;
			min = ind;
		}

		d_label[ind] = min;
		d_state[ind] = state;
	}
}



__global__ void resolve_plateaux(int NX, int NY,
					const unsigned char *d_array,
									int *d_label,
							const int *d_state,
									int *d_newstate)
{
	// resolve non-minimal plateaux changing states from 2, 3 to 0

	int i, j, si, sj, ind, sind,
		label, state, nstate,
		nind[4], snind[4];
	bool valid,
		ncond[4], sbcond[4];
	
	__shared__ unsigned char s_array[BLOCK];
	__shared__ int s_state[BLOCK];
	__shared__ bool s_change;

	// define global indices
	i = threadIdx.x + blockIdx.x*blockDim.x;
	j = threadIdx.y + blockIdx.y*blockDim.y;
	si = threadIdx.x + 1;
	sj = threadIdx.y + 1;

	valid = i < NX && j < NY; // && i >= 0 && j >= 0

	if (valid)
	{
		ind = i + j*NX;
		sind = si + sj*BLOCK_EX;

		// initialise neighbour indices and conditions
		nind[0] = ind - NX;				ncond[0] = j > 0;
		nind[1] = ind - 1;				ncond[1] = i > 0;
		nind[2] = ind + 1;				ncond[2] = i + 1 < NX;
		nind[3] = ind + NX;				ncond[3] = j + 1 < NY;
		snind[0] = sind - BLOCK_EX;		sbcond[0] = sj == 1;
		snind[1] = sind - 1;			sbcond[1] = si == 1;
		snind[2] = sind + 1;			sbcond[2] = si == BLOCK_X;
		snind[3] = sind + BLOCK_EX;		sbcond[3] = sj == BLOCK_Y;

		label = d_label[ind];

		// copy data into shared memory, including extra border
		s_array[sind] = d_array[ind];
		s_state[sind] = d_state[ind];
		for (int n = 0; n < 4; ++n)
			if (sbcond[n] && ncond[n])
			{
				s_array[snind[n]] = d_array[nind[n]];
				s_state[snind[n]] = d_state[nind[n]];
			}
	}

	do
	{
		__syncthreads();
		s_change = false;
		__syncthreads();

		if (valid)
		{
			state = s_state[sind];

			if (state >= 2 || state < 0)
			{
				for (int n = 0; n < 4; ++n)
				{
					nstate = s_state[snind[n]] - 1;
					if (ncond[n] && nstate < 0 && s_array[snind[n]] == s_array[sind] && (state >= 2 || state < nstate))
					{
						state = nstate;
						label = nind[n];
					}
				}
				// if state changed update shared and global change variables
				if (state != s_state[sind])
				{
					s_change = true;
					change = true;
				}
			}
		}

		__syncthreads();
		if (valid)
			s_state[sind] = state;
	} while (s_change);

	if (valid)
	{
		d_label[ind] = label;
		d_newstate[ind] = s_state[sind];
	}
}



__global__ void propagate_labels(int NX, int NY,
								int *d_label)
{
	// propagate labels uphill updating current from its label

	int i, j, ind,
		newlab, oldlab;

	// define global indices
	i = threadIdx.x + blockIdx.x*blockDim.x;
	j = threadIdx.y + blockIdx.y*blockDim.y;

	if (i < NX && j < NY) // && i >= 0 && j >= 0
	{
		ind = i + j*NX;

		oldlab = ind;
		newlab = d_label[ind];
		while(newlab != oldlab)
		{
			oldlab = newlab;
			newlab = d_label[oldlab];
		}
		d_label[ind] = newlab;
	}
}



__global__ void unify_plateau_labels(int NX, int NY,
									int *d_label,
								const int *d_state)
{
	// unify multiple labels within minimal plateaux

	int i, j, ind,
		nind[2];
	bool ncond[2];

	// define global indices
	i = threadIdx.x + blockIdx.x*blockDim.x;
	j = threadIdx.y + blockIdx.y*blockDim.y;

	if (i < NX && j < NY) // && i >= 0 && j >= 0
	{
		ind = i + j*NX;

		if (d_state[ind] >= 2)
		{
			// initialise neighbour indices and conditions
			nind[0] = ind - NX;	ncond[0] = j > 0;
			nind[1] = ind - 1;	ncond[1] = i > 0;

			for (int n = 0; n < 2; ++n)
				if (ncond[n] && d_state[nind[n]] >= 2)
				{
					Union(d_label, ind, nind[n]);
				}
		}
	}
}

__global__ void find_new_minima(int NX, int NY,
				const unsigned char *d_array,
							const int *d_label,
								int *d_newmin)
{
	// find minimal watershed heights for each label
	// and store in newmin array

	int i, j, ind,
		nind[4];
	bool ncond[4];

	// define global indices
	i = threadIdx.x + blockIdx.x*blockDim.x;
	j = threadIdx.y + blockIdx.y*blockDim.y;

	if (i < NX && j < NY) // && i >= 0 && j >= 0
	{
		ind = i + j*NX;

		// initialise neighbour indices and conditions
		nind[0] = ind - NX;	ncond[0] = j > 0;
		nind[1] = ind - 1;	ncond[1] = i > 0;
		nind[2] = ind + 1;	ncond[2] = i + 1 < NX;
		nind[3] = ind + NX;	ncond[3] = j + 1 < NY;

		for (int n = 0; n < 4; ++n)
			if (ncond[n] && d_label[nind[n]] != d_label[ind])
			{
				int candidate = (d_array[nind[n]] > d_array[ind]) ? d_array[nind[n]] : d_array[ind];
				atomicMin(&d_newmin[d_label[ind]], candidate);
			}
	}
}

__global__ void update_array(int NX, int NY,
						unsigned char *d_array,
							const int *d_label,
							const int *d_newmin)
{
	// transform image landscape replacing lower values with new minima

	int i, j, ind;

	// define global indices
	i = threadIdx.x + blockIdx.x*blockDim.x;
	j = threadIdx.y + blockIdx.y*blockDim.y;

	if (i < NX && j < NY) // && i >= 0 && j >= 0
	{
		ind = i + j*NX;

		if (d_array[ind] < d_newmin[d_label[ind]])
			d_array[ind] = d_newmin[d_label[ind]];
	}
}	